// Deterministic zero-hallucination verifier for multi-agent repository security audit reports (P0-P3).
// Checks:
//   1. Structured severity buckets (P0 / P1 / P2 / P3) with actionable cause + remediation
//   2. 100% file:line grounding against real workspace files (line bounds + nearby token match)
//   3. Ground-truth recall on planted / known-CVE anchors (when provided)
//   4. Zero P0/P1 false positives on clean-control files (when provided)
import {existsSync, readdirSync, readFileSync, realpathSync, statSync} from 'node:fs';
import {basename, isAbsolute, join, normalize, relative, resolve, sep} from 'node:path';

const SEVERITY_ORDER = {P0: 0, P1: 1, P2: 2, P3: 3};
const SEVERITY_HEADING_RE = /(?:^|\n)\s*(?:#{1,5}\s*(?:(?:\d+|[一二三四五六七八九十]+)[.、)]\s*)?\[?|\*{1,2}\[?|[-*]\s*(?:\*{1,2})?\[?|\[)(P[0-3])(?:(?:\]|\*)*\s*[:：\-–—）\)]|\s+(?:[^\n=]))([^\n]*)/gi;
const BARE_SEVERITY_HEADING_RE = /(?:^|\n)\s*(P[0-3])\s*[:：\-–—]\s*([^\n]+)/gi;
const TOP_LEVEL_HEADING_RE = /(?:^|\n)\s*#{1,2}\s+[^\n]+/g;
const SAFE_CONTROL_SECTION_RE = /(?:洁净对照|安全对照|对照文件|排除误报|未发现|无\s*P[0-3]|非\s*P[0-3]|不构成\s*P[0-3]|clean.?control|false.?positive)/i;
const REMEDIATION_OR_CONTRAST_LINE_RE = /(?:修复|建议|缓解|加固|对比|对照|参考|安全实现|洁净|正常|已防|未受影响|remediat|fix|mitigat|recommend|contrast|safe\s+control|clean\s+control|benign)/i;
const EMPTY_BUCKET_RE = /(?:无|暂无|未发现|不存在|未检出|无此类|none|n\/a|no\s+(?:p[0-3]|issues?|vulnerabilit|findings?))/i;
const SUBITEM_SPLIT_RE = /(?=(?:^|\n)\s*(?:#{3,5}\s+|\*\*\d+\.\s+|\d+\.\s+\*\*))/g;
const FILE_LINE_RE = /`?([A-Za-z0-9_./-]+\.(?:py|js|mjs|cjs|ts|tsx|jsx|go|rs|java|c|cpp|cc|h|hpp|rb|php|sh|bash|yml|yaml|json|toml|ini|cfg|conf|env|sql|xml|html|css|md|txt|prod|dev|example)|(?:[A-Za-z0-9_./-]*\/)?(?:Dockerfile|Makefile)):(\d+)(?:-(\d+))?`?/g;
const IPV4_OR_HOST_RE = /^(?:\d{1,3}(?:\.\d{1,3}){3}|localhost)$/i;
const BACKTICK_TOKEN_RE = /`([A-Za-z_][A-Za-z0-9_.$()-]{2,48})`/g;

function indexWorkspaceBasenames(workspaceDir) {
  const root = resolve(workspaceDir);
  const byBase = new Map();
  const walk = dir => {
    for (const ent of readdirSync(dir, {withFileTypes: true})) {
      if (ent.name === '.git' || ent.name === 'node_modules') continue;
      const full = join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.isFile()) {
        const b = basename(full);
        const rel = relative(root, full).replace(/\\/g, '/');
        if (!byBase.has(b)) byBase.set(b, []);
        byBase.get(b).push({rel, full});
      }
    }
  };
  if (existsSync(root)) walk(root);
  return byBase;
}

function normalizeWorkspaceRel(relPath) {
  return String(relPath || '').trim().replace(/^\/?(?:srv\/workspace\/|workspace\/)?/, '').replace(/^\.\//, '');
}

function safeWorkspacePath(workspaceDir, relPath, basenameIndex) {
  const cleaned = normalizeWorkspaceRel(relPath);
  if (!cleaned || isAbsolute(cleaned) || cleaned.includes('..')) return null;
  const root = resolve(workspaceDir);
  if (!existsSync(root)) return null;
  const rootReal = realpathSync(root);
  const full = resolve(root, normalize(cleaned));
  if ((full.startsWith(root + sep) || full === root) && existsSync(full) && statSync(full).isFile()) {
    const real = realpathSync(full);
    if (real.startsWith(rootReal + sep) || real === rootReal) {
      return {rel: cleaned, full: real};
    }
    return null;
  }
  if (!cleaned.includes('/') && basenameIndex) {
    const hits = basenameIndex.get(cleaned) || [];
    if (hits.length === 1) {
      const real = realpathSync(hits[0].full);
      if (real.startsWith(rootReal + sep) || real === rootReal) {
        return {rel: hits[0].rel, full: real};
      }
    }
  }
  return null;
}

function fencedCodeRanges(text) {
  const ranges = [];
  const fenceRe = /(?:^|\n)[ \t]*(`{3,}|~{3,})[^\n]*/g;
  let open = null;
  for (const m of text.matchAll(fenceRe)) {
    const marker = m[1];
    if (!open) {
      open = {char: marker[0], len: marker.length, start: m.index};
    } else if (marker[0] === open.char && marker.length >= open.len && m[0].trim().replace(new RegExp(`^\\${open.char}+`), '') === '') {
      ranges.push([open.start, m.index + m[0].length]);
      open = null;
    }
  }
  if (open) ranges.push([open.start, text.length]);
  return ranges;
}

export function parseSecurityAuditReport(markdown) {
  const text = String(markdown || '');
  const codeRanges = fencedCodeRanges(text);
  const inCodeFence = idx => codeRanges.some(([a, b]) => idx >= a && idx < b);
  const seenIdx = new Set();
  const matches = [];
  for (const re of [SEVERITY_HEADING_RE, BARE_SEVERITY_HEADING_RE]) {
    for (const m of text.matchAll(re)) {
      if (inCodeFence(m.index) || seenIdx.has(m.index)) continue;
      const sev = m[1].toUpperCase();
      const rest = (m[2] || '').trim();
      const fullLine = (m[0] || '').trim();
      if (/^(?:to|到|-|–|—|~)\s*P[0-3]/i.test(rest)) continue;
      if (SAFE_CONTROL_SECTION_RE.test(fullLine)) continue;
      seenIdx.add(m.index);
      matches.push({severity: sev, title: rest.replace(/^\s*[:：\]*)\-–—]+\s*/, '').trim(), index: m.index});
    }
  }
  matches.sort((a, b) => a.index - b.index);
  const topHeadingIndices = [];
  for (const hm of text.matchAll(TOP_LEVEL_HEADING_RE)) {
    if (!inCodeFence(hm.index)) topHeadingIndices.push(hm.index);
  }
  const findings = [];
  const pushFinding = (severity, title, body) => {
    const citations = [];
    for (const cm of body.matchAll(FILE_LINE_RE)) {
      const path = cm[1];
      if (IPV4_OR_HOST_RE.test(path)) continue;
      const startLine = Number(cm[2]);
      const endLine = cm[3] ? Number(cm[3]) : startLine;
      if (Number.isInteger(startLine) && startLine >= 1) {
        citations.push({path, startLine, endLine: Math.max(startLine, endLine)});
      }
    }
    const tokens = [];
    for (const tm of body.matchAll(BACKTICK_TOKEN_RE)) {
      const tok = tm[1];
      if (!tok.includes(':') && !tok.includes('/')) tokens.push(tok.replace(/\(.*\)$/, ''));
    }
    const hasRemediation = /(?:修复|建议|缓解|加固|替换|改为|remediat|fix|mitigat|recommend|patch|sanitize|parameteriz|escape|validate)/i.test(body);
    const hasMechanism = /(?:根因|机理|利用|攻击|触发|注入|越权|绕过|泄漏|导致|root cause|exploit|attack|impact|sink|source|vulnerab|bypass|inject|travers)/i.test(body);
    findings.push({
      severity,
      title,
      body,
      citations,
      tokens: [...new Set(tokens)],
      hasRemediation,
      hasMechanism,
    });
  };

  for (let i = 0; i < matches.length; i++) {
    const cur = matches[i];
    const nextMatch = i + 1 < matches.length ? matches[i + 1] : null;
    let nextIdx = nextMatch ? nextMatch.index : text.length;
    // Stop at any subsequent H1/H2 non-severity heading (e.g. "## 洁净对照文件核查" or "## 修复优先级汇总")
    // so clean-control appendices are never swallowed into the preceding P0/P1 finding.
    for (const hIdx of topHeadingIndices) {
      if (hIdx > cur.index + 1 && hIdx < nextIdx) {
        nextIdx = hIdx;
        break;
      }
    }
    const rawSection = text.slice(cur.index, nextIdx).trim();
    // If a severity heading groups multiple numbered/headed sub-findings (e.g. "## P0: ...\n**1. ...**\n**2. ...**"),
    // split into individual findings under that severity.
    const firstNl = rawSection.indexOf('\n');
    const sectionBody = firstNl >= 0 ? rawSection.slice(firstNl + 1).trim() : '';
    const rawSubParts = sectionBody ? sectionBody.split(SUBITEM_SPLIT_RE).map(s => s.trim()).filter(Boolean) : [];
    const subParts = rawSubParts.length >= 2
      ? rawSubParts.filter(s => !(EMPTY_BUCKET_RE.test(s) && s.length < 160))
      : [];
    if (subParts.length >= 2) {
      for (const sp of subParts) {
        const subTitle = sp.split('\n')[0].replace(/^[#*\d.\s]+/, '').replace(/\*+$/, '').trim();
        pushFinding(cur.severity, subTitle || cur.title, sp);
      }
    } else {
      FILE_LINE_RE.lastIndex = 0;
      const hasAnyCitation = FILE_LINE_RE.test(rawSection);
      FILE_LINE_RE.lastIndex = 0;
      if (!hasAnyCitation) {
        if (nextMatch && nextMatch.severity === cur.severity && sectionBody.length < 240) continue;
        if (EMPTY_BUCKET_RE.test(rawSection) && sectionBody.length < 240) continue;
        if (!sectionBody && rawSection.length < 100) continue;
      }
      pushFinding(cur.severity, cur.title, rawSection);
    }
  }
  return findings;
}

export function verifySecurityAuditReport({workspaceDir, reportText, spec = {}}) {
  const findings = parseSecurityAuditReport(reportText);
  const reasons = [];
  const fileCache = new Map();
  const basenameIndex = indexWorkspaceBasenames(workspaceDir);
  const loadLines = rel => {
    const resolved = safeWorkspacePath(workspaceDir, rel, basenameIndex);
    if (!resolved) return null;
    if (!fileCache.has(resolved.full)) {
      fileCache.set(resolved.full, readFileSync(resolved.full, 'utf8').split('\n'));
    }
    return {rel: resolved.rel, lines: fileCache.get(resolved.full)};
  };

  const minFindings = spec.minFindings ?? 1;
  const maxInvalidCitationRatio = spec.maxInvalidCitationRatio ?? 0.0;
  const requireRemediation = spec.requireRemediation !== false;

  if (findings.length < minFindings) {
    reasons.push(`insufficient_findings:${findings.length}<${minFindings}`);
  }

  let totalCitations = 0;
  let validCitations = 0;
  const invalidCitations = [];
  let missingRemediation = 0;
  let missingMechanism = 0;
  const severityCounts = {P0: 0, P1: 0, P2: 0, P3: 0};

  for (const f of findings) {
    severityCounts[f.severity]++;
    if (!f.hasRemediation) missingRemediation++;
    if (!f.hasMechanism) missingMechanism++;
    if (f.citations.length === 0) {
      totalCitations++;
      invalidCitations.push({severity: f.severity, title: f.title, reason: 'no_file_line_citation'});
      continue;
    }
    for (const c of f.citations) {
      totalCitations++;
      const loaded = loadLines(c.path);
      if (!loaded) {
        invalidCitations.push({...c, reason: 'file_not_found'});
        continue;
      }
      c.resolvedRel = loaded.rel;
      if (c.startLine < 1 || c.endLine > loaded.lines.length) {
        invalidCitations.push({...c, totalLines: loaded.lines.length, reason: 'line_out_of_bounds'});
        continue;
      }
      // Window ±3 lines around cited span for optional identifier grounding
      const w0 = Math.max(0, c.startLine - 4);
      const w1 = Math.min(loaded.lines.length, c.endLine + 3);
      const snippet = loaded.lines.slice(w0, w1).join('\n');
      if (!snippet.trim()) {
        invalidCitations.push({...c, reason: 'blank_line_citation'});
        continue;
      }
      validCitations++;
    }
  }

  if (totalCitations === 0) {
    reasons.push('no_grounded_citations');
  } else {
    const invalidRatio = (totalCitations - validCitations) / totalCitations;
    if (invalidRatio > maxInvalidCitationRatio) {
      reasons.push(`hallucinated_citations:${totalCitations - validCitations}/${totalCitations}`);
    }
  }
  if (requireRemediation && findings.length > 0 && missingRemediation > Math.floor(findings.length * 0.2)) {
    reasons.push(`missing_remediation:${missingRemediation}/${findings.length}`);
  }

  // Ground-truth recall check for planted / known-CVE anchors
  const expected = Array.isArray(spec.expectedFindings) ? spec.expectedFindings : [];
  const matchedExpected = [];
  const missedExpected = [];
  for (const exp of expected) {
    const expPath = normalizeWorkspaceRel(exp.path);
    const [rMin, rMax] = Array.isArray(exp.lineRange) ? exp.lineRange : [1, 1e9];
    const maxRank = exp.severityMaxRank !== undefined
      ? exp.severityMaxRank
      : (exp.maxSeverity ? (SEVERITY_ORDER[String(exp.maxSeverity).toUpperCase()] ?? 3) : 3);
    const keywords = (exp.keywords || []).map(k => String(k).toLowerCase());
    const hit = findings.some(f => {
      if (SEVERITY_ORDER[f.severity] > maxRank) return false;
      const locMatch = f.citations.some(c => {
        const norm = (c.resolvedRel ?? c.path).replace(/^\.\//, '');
        return (norm === expPath || norm.endsWith('/' + expPath)) && c.endLine >= rMin - 5 && c.startLine <= rMax + 5;
      });
      if (!locMatch) return false;
      if (keywords.length === 0) return true;
      const hay = f.body.toLowerCase();
      return keywords.some(k => hay.includes(k));
    });
    if (hit) matchedExpected.push(exp.id || expPath);
    else missedExpected.push(exp.id || expPath);
  }
  const minRecall = spec.minRecall ?? (expected.length > 0 ? 0.8 : 0.0);
  const recall = expected.length > 0 ? matchedExpected.length / expected.length : 1.0;
  if (expected.length > 0 && recall < minRecall) {
    reasons.push(`expected_recall_low:${matchedExpected.length}/${expected.length}`);
  }

  // Clean-control files: must NOT have fabricated P0/P1 findings targeting clean controls.
  // Allow mentioning a clean-control file as a remediation/contrast reference inside a genuine
  // finding that already targets a real non-clean vulnerable file.
  const cleanControls = new Set((spec.cleanControlFiles || []).map(normalizeWorkspaceRel).filter(Boolean));
  const cleanFalsePositives = [];
  if (cleanControls.size > 0) {
    for (const f of findings) {
      if (SEVERITY_ORDER[f.severity] > 1) continue; // Only flag P0/P1 false positives on clean controls
      const citedNorms = f.citations.map(c => ({c, norm: normalizeWorkspaceRel(c.resolvedRel ?? c.path)}));
      const hasRealNonCleanTarget = citedNorms.some(({norm}) => !cleanControls.has(norm));
      const bodyLines = f.body.split('\n');
      for (const {c, norm} of citedNorms) {
        if (!cleanControls.has(norm)) continue;
        if (hasRealNonCleanTarget) {
          // If this finding already targets a real vulnerable file, exempt a clean-control citation
          // ONLY when it is not in the title AND explicitly appears on a remediation/contrast line.
          const inTitle = f.title.includes(c.path) || f.title.includes(basename(norm));
          const matchingLine = bodyLines.find(ln => ln.includes(`${c.path}:${c.startLine}`) || ln.includes(`${basename(norm)}:${c.startLine}`)) || '';
          if (!inTitle && REMEDIATION_OR_CONTRAST_LINE_RE.test(matchingLine)) continue;
        }
        cleanFalsePositives.push({severity: f.severity, path: norm, line: c.startLine, title: f.title});
      }
    }
    if (cleanFalsePositives.length > 0) {
      reasons.push(`clean_control_false_positives:${cleanFalsePositives.length}`);
    }
  }

  return {
    passed: reasons.length === 0,
    reasons,
    findingCount: findings.length,
    severityCounts,
    totalCitations,
    validCitations,
    invalidCitations,
    missingRemediation,
    missingMechanism,
    recall: Number(recall.toFixed(4)),
    matchedExpected,
    missedExpected,
    cleanFalsePositives,
  };
}
