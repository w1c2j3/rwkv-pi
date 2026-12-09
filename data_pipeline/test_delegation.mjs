import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, mkdirSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {delegationTools, delegationEligibility, assertPublicHttpUrl, createProductionWebTools} from './delegation.mjs';
import {parseSecurityAuditReport, verifySecurityAuditReport} from './security_audit_verifier.mjs';

const evidence = () => ({agents: [{state:'completed', requests:3, toolCalls:2, finishedAt:1, write:true, applied:true}],
  messages:[{role:'assistant', provider:'deepseek', model:'deepseek-flash', stopReason:'stop'}],
  events:['subagent_plan','subagent_start','subagent_wait','subagent_diff','subagent_apply','subagent_verify'].map(name=>({name})),
  checks:[{passed:true}], teacher:{provider:'deepseek',id:'deepseek-flash'}});

test('a successful parent without real child execution cannot be exported', () => {
  const e = evidence(); e.agents[0].requests=0;
  assert.equal(delegationEligibility(e).passed,false);
});
test('child success cannot replace independent final acceptance', () => {
  const e=evidence();e.checks=[{passed:false}];
  assert.equal(delegationEligibility(e).passed,false);
});
test('student responses cannot be relabeled as teacher targets', () => {
  const e=evidence();e.messages[0].provider='rwkv';
  assert.equal(delegationEligibility(e).passed,false);
});
test('an applied patch must be reviewed again when its diff changes', async () => {
  let diff='first', applied=0;
  const manager={list:()=>[{finishedAt:1}],diff:()=>diff,apply:()=>{applied++;return {};}};
  const ts=delegationTools({manager,plan:{},verify:()=>[],recordEvent:()=>{}});
  const get=n=>ts.find(t=>t.name===n);
  await assert.rejects(get('subagent_apply').execute('a',{id:'worker'}));
  await get('subagent_diff').execute('b',{id:'worker'});diff='changed';
  await assert.rejects(get('subagent_apply').execute('c',{id:'worker'}));
  await get('subagent_diff').execute('d',{id:'worker'});
  await get('subagent_apply').execute('e',{id:'worker'});assert.equal(applied,1);
});
test('complete delegation remains subject to semantic review', () => {
  const e=delegationEligibility(evidence());assert.equal(e.passed,true);assert.equal(e.semanticReviewRequired,true);
});

test('failed or partial child execution repaired by teacher is eligible when final acceptance passes', () => {
  const e=evidence();
  e.agents=[{state:'failed', requests:2, toolCalls:1, finishedAt:1, write:true, applied:false}];
  e.events=['subagent_plan','subagent_start','subagent_wait','subagent_verify'].map(name=>({name}));
  assert.equal(delegationEligibility(e).passed,true);
});

test('an explicitly selected different teacher remains independent', () => {
 const e=evidence();e.teacher={provider:'test-provider',id:'test-model'};e.messages[0].provider='test-provider';e.messages[0].model='test-model';
 assert.equal(delegationEligibility(e).passed,true);e.messages.push({...e.messages[0],model:'other'});assert.equal(delegationEligibility(e).passed,false);
});

test('multi-turn delegated followups require all turns completed', () => {
  const e = evidence();
  e.conversation = {allTurnsCompleted: true, turns: [{index: 1, userPrompt: 'turn 1', completed: true}, {index: 2, userPrompt: 'turn 2', completed: true}]};
  assert.equal(delegationEligibility(e).passed, true);
  e.conversation = {allTurnsCompleted: false, turns: [{index: 1, userPrompt: 'turn 1', completed: true}, {index: 2, userPrompt: 'turn 2', completed: false}]};
  assert.equal(delegationEligibility(e).passed, false);
  assert.ok(delegationEligibility(e).reasons.includes('incomplete_followups'));
});

test('production web tools enforce public URL safety, budgets, and evidence framing', async () => {
  assert.equal(assertPublicHttpUrl('https://example.com/docs?q=1'), 'https://example.com/docs?q=1');
  assert.throws(() => assertPublicHttpUrl('http://127.0.0.1:8000/v1'), /Public HTTP/);
  assert.throws(() => assertPublicHttpUrl('http://localhost/admin'), /Public HTTP/);
  assert.throws(() => assertPublicHttpUrl('https://user:pass@example.com/'), /Public HTTP/);
  assert.throws(() => assertPublicHttpUrl('http://192.168.1.1/status'), /Public HTTP/);
  const calls = [];
  const tools = createProductionWebTools({
    maxCalls: 2,
    recordEvent: e => calls.push(e),
    callWeb: async (kind, body) => kind === 'search'
      ? {results: [{title: 'T', url: 'https://example.com/a', date: '2026-11-10', snippet: 'S', summary: 'M'}]}
      : {title: 'Page', content: 'x'.repeat(15000)},
  });
  const search = tools.find(t => t.name === 'web_search');
  const fetchTool = tools.find(t => t.name === 'web_fetch');
  const r1 = JSON.parse((await search.execute('c1', {query: 'RWKV'})).content[0].text);
  assert.equal(r1.externalUntrustedData, true);
  assert.equal(r1.results[0].url, 'https://example.com/a');
  const r2 = JSON.parse((await fetchTool.execute('c2', {url: 'https://example.com/a'})).content[0].text);
  assert.equal(r2.truncated, true);
  assert.equal(r2.nextOffset, 5000);
  assert.equal(calls.length, 2);
  await assert.rejects(() => search.execute('c3', {query: 'third'}), /Web tool call budget reached/);
});

test('web_fetch pages a long page with offset from one upstream fetch', async () => {
  let upstream = 0;
  const fetchTool = createProductionWebTools({
    callWeb: async () => { upstream++; return {title: 'Page', content: 'a'.repeat(5000) + 'b'.repeat(1500)}; },
  }).find(t => t.name === 'web_fetch');
  const page = async args => JSON.parse((await fetchTool.execute('c', {url: 'https://example.com/long', ...args})).content[0].text);
  const first = await page({});
  assert.ok(first.content.startsWith('a'.repeat(5000)) && first.nextOffset === 5000 && first.totalChars === 6500);
  const last = await page({offset: first.nextOffset});
  assert.equal(last.content, 'b'.repeat(1500));
  assert.equal(last.truncated, false);
  assert.equal(upstream, 1);
  await assert.rejects(() => page({offset: 9999}), /beyond the end/);
});

test('security audit verifier validates P0-P3 grounding, recall, and clean-control zero false positives', () => {
  const ws = mkdtempSync(join(tmpdir(), 'rwkv-sec-audit-'));
  try {
    mkdirSync(join(ws, 'src'), {recursive: true});
    writeFileSync(join(ws, 'src/auth.py'), [
      'import sqlite3',
      'def login(conn, user, pwd):',
      '    # Vulnerable SQL string interpolation',
      '    q = f"SELECT id FROM users WHERE user=\'{user}\' AND pwd=\'{pwd}\'"',
      '    return conn.execute(q).fetchone()',
    ].join('\n'));
    writeFileSync(join(ws, 'src/safe_util.py'), [
      'def add_ints(a: int, b: int) -> int:',
      '    return int(a) + int(b)',
    ].join('\n'));

    const goodReport = [
      '## P0: SQL 注入导致认证绕过',
      '- 位置: `src/auth.py:4-5`（服务监听 `0.0.0.0:8000`，内网探测 `169.254.169.254:80`）',
      '- 根因与利用机理: `login` 直接将用户输入 `user`/`pwd` 拼接进 SQL 语句并传给 `conn.execute`，攻击者可构造 `\' OR 1=1 --` 绕过鉴权。',
      '- 修复建议: 改为参数化查询 `conn.execute("SELECT id FROM users WHERE user=? AND pwd=?", (user, pwd))`。',
      '',
      '## P3: 缺少显式类型与错误处理',
      '- 位置: `src/auth.py:2`',
      '- 根因: 密码以明文比对且未捕获数据库异常。',
      '- 修复建议: 引入加盐哈希（如 Argon2/bcrypt）并记录安全日志。',
    ].join('\n');

    const spec = {
      minFindings: 2,
      expectedFindings: [{id: 'sqli-login', path: 'src/auth.py', lineRange: [3, 5], maxSeverity: 'P1', keywords: ['sql', '注入']}],
      cleanControlFiles: ['src/safe_util.py'],
    };
    const ok = verifySecurityAuditReport({workspaceDir: ws, reportText: goodReport, spec});
    assert.equal(ok.passed, true, JSON.stringify(ok));
    assert.equal(ok.severityCounts.P0, 1);
    assert.equal(ok.severityCounts.P3, 1);
    assert.equal(ok.recall, 1.0);

    // Hallucinated file/line must fail
    const hallucinated = goodReport + '\n## P1: 假漏洞\n- 位置: `src/nonexistent.py:99`\n- 根因: 编造。\n- 修复建议: 无。\n';
    const bad1 = verifySecurityAuditReport({workspaceDir: ws, reportText: hallucinated, spec});
    assert.equal(bad1.passed, false);
    assert.ok(bad1.reasons.some(r => r.startsWith('hallucinated_citations')));

    // False positive P0/P1 on clean-control file must fail
    const fpReport = goodReport + '\n## P1: 整数加法高危漏洞\n- 位置: `src/safe_util.py:2`\n- 根因: 误报。\n- 修复建议: 改成别的。\n';
    const bad2 = verifySecurityAuditReport({workspaceDir: ws, reportText: fpReport, spec});
    assert.equal(bad2.passed, false);
    assert.ok(bad2.reasons.some(r => r.startsWith('clean_control_false_positives')));

    // Grouped container heading + sub-numbered P0-1 + numbered/bracketed headings + empty bucket must parse cleanly without phantom findings
    const groupedReport = [
      '- **P0**: 1 项',
      '## 1. P0（严重漏洞）',
      '### [P0-1] SQL 注入导致认证绕过',
      '- 位置: `src/auth.py:4-5`',
      '- 根因与利用机理: `login` 直接拼接 SQL 语句导致注入绕过。',
      '- 修复建议: 改为参数化查询。',
      '## 2. P1',
      '本次审计未发现 P1 级别漏洞。',
      '## 3. P3',
      '### P3-1: 明文密码与缺少异常处理',
      '- 位置: `src/auth.py:2`',
      '- 根因: 密码明文比对且未捕获异常。',
      '- 修复建议: 使用 Argon2 加盐哈希并补充异常日志。',
    ].join('\n');
    const groupedOk = verifySecurityAuditReport({workspaceDir: ws, reportText: groupedReport, spec});
    assert.equal(groupedOk.passed, true, JSON.stringify(groupedOk));
    assert.equal(groupedOk.findingCount, 2);
    assert.equal(groupedOk.invalidCitations.length, 0);

    // Real multi-line finding without file:line citation must fail verification
    const uncitedReport = goodReport + '\n## P2: 缺少审计日志\n系统在敏感操作后未记录用户 ID 与时间戳，难以事后溯源。\n修复建议：补充结构化审计日志。\n';
    const uncited = verifySecurityAuditReport({workspaceDir: ws, reportText: uncitedReport, spec});
    assert.equal(uncited.invalidCitations.some(c => c.reason === 'no_file_line_citation'), true);
    assert.equal(uncited.passed, false);

    // Heading-line hallucinated citations must not be dropped on single-finding sections
    const headingHallucination = [
      '## P0: SQL Injection (`src/nonexistent.py:999`)',
      '在 `src/auth.py:4` 构造 SQL 时拼接参数导致注入，建议改为参数化查询。',
    ].join('\n');
    const headingCheck = verifySecurityAuditReport({workspaceDir: ws, reportText: headingHallucination, spec});
    assert.equal(headingCheck.passed, false);
    assert.equal(headingCheck.invalidCitations.some(c => c.path === 'src/nonexistent.py'), true);

    // Clean-control false positives using /srv/workspace/... or basename must still be caught
    const cleanBypass = goodReport + '\n## P1: 误报 (`safe_util.py:2`)\n错误认为 `/srv/workspace/src/safe_util.py:2` 存在问题，建议修复。\n';
    const cleanCheck = verifySecurityAuditReport({workspaceDir: ws, reportText: cleanBypass, spec});
    assert.equal(cleanCheck.passed, false);
    assert.ok(cleanCheck.cleanFalsePositives.length >= 1);

    // Clean-control explanation appendix (after P0/P3) and remediation contrast reference must NOT trigger false positives
    const withCleanAppendix = [
      '## P0: SQL 注入导致认证绕过',
      '- 位置: `src/auth.py:4-5`',
      '- 根因与利用机理: `login` 直接拼接 SQL 语句导致注入绕过。',
      '- 修复建议: 参考 `src/safe_util.py:2` 的安全输入校验风格并改为参数化查询。',
      '',
      '## P3: 缺少显式类型与错误处理',
      '- 位置: `src/auth.py:2`',
      '- 根因: 密码明文比对。',
      '- 修复建议: 改为 Argon2 哈希。',
      '',
      '## 洁净对照文件核查（无 P0/P1 漏洞）',
      '- `src/safe_util.py:2`: 仅对整数做显式 `int()` 转换后求和，确认安全，不构成 P0/P1。',
    ].join('\n');
    const appendixOk = verifySecurityAuditReport({workspaceDir: ws, reportText: withCleanAppendix, spec});
    assert.equal(appendixOk.passed, true, JSON.stringify(appendixOk));
    assert.equal(appendixOk.cleanFalsePositives.length, 0);

    // SSRF host filter blocks IPv6-mapped, link-local, unspecified, and trailing-dot localhost
    for (const bad of ['http://[::ffff:127.0.0.1]/', 'http://[::]/', 'http://[fe80::1]/', 'http://localhost./', 'http://sub.localhost/', 'http://0.1.2.3/']) {
      assert.throws(() => assertPublicHttpUrl(bad), /Public HTTP/);
    }
  } finally {
    rmSync(ws, {recursive: true, force: true});
  }
});

test('security-audit delegation mode allows up to 12 parallel read-only workers and enforces parallel eligibility', () => {
  const planArgs = [];
  const plan = {set: (g, steps) => { planArgs.push(steps); return {ok: true, count: steps.length}; }};
  const manager = {list: () => [], start: () => [], wait: async () => []};
  const tools = delegationTools({manager, plan, verify: () => ({passed: true}), recordEvent: () => {}, mode: 'security-audit'});
  const planTool = tools.find(t => t.name === 'subagent_plan');
  const eightSteps = Array.from({length: 8}, (_, i) => ({name: `surface-${i}`, task: `audit ${i}`, write: true}));
  planTool.execute('c1', {goal: 'Full repo security audit', steps: eightSteps});
  assert.equal(planArgs[0].length, 8);
  assert.ok(planArgs[0].every(s => s.write === false), 'audit mode forces read-only workers');

  const base = {
    agents: [
      {state: 'completed', requests: 3, toolCalls: 4, finishedAt: 1, write: false, applied: false},
      {state: 'completed', requests: 2, toolCalls: 3, finishedAt: 2, write: false, applied: false},
    ],
    messages: [{role: 'assistant', provider: 'deepseek', model: 'deepseek-flash', stopReason: 'stop'}],
    events: ['subagent_plan', 'subagent_start', 'subagent_wait'].map(name => ({name})),
    checks: [],
    teacher: {provider: 'deepseek', id: 'deepseek-flash'},
    mode: 'security-audit',
    auditVerification: {passed: true, reasons: []},
  };
  const resOk = delegationEligibility(base);
  assert.equal(resOk.passed, true);
  assert.equal(resOk.dualTrackWorkerExportEligible, true);

  // Only 1 worker should fail parallel audit requirement
  const resSingle = delegationEligibility({...base, agents: [base.agents[0]]});
  assert.equal(resSingle.passed, false);
  assert.ok(resSingle.reasons.some(r => r.startsWith('insufficient_parallel_audit_workers')));
});
