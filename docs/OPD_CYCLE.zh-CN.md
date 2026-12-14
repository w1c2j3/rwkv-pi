# 原生 Pi 短周期后训练操作手册

建议在本版开智权重上采学生轨迹，先用外部验收过的局部动作做交叉熵训练（CE），再用同一批样本比较选择性蒸馏。每轮先固定数据、生成策略、压缩配置、验收器和任务集合。服务使用相同的模型 ID 不足以证明权重相同，另外保存每个 .pth 的 SHA-256。

## 时间安排

| 时间 | 应交付的结果 | 退出条件 |
| --- | --- | --- |
| 开智的三天内 | 为独立的训练池准备初始文件、隐藏检查、参考解、去重表和留出集。用旧版试跑环境 | 初始行为断言失败，已知解通过。排除无效任务与评测近重复 |
| OPD 第 0–2 小时 | 固定新版权重，跑工具格式、四轮记忆、环境和独立小面板基线 | 输入缺失、检验器异常或推理崩溃先修管线 |
| 第 2–12 小时 | 本版学生采样。简单题一次成功只留一份。失败点保留现场，教师给一个动作，学生继续 | 按独立任务、有效决策和活跃 token 三种口径计量。重复采样集中在有不同结果的任务 |
| 第 12–18 小时 | 同一基座、种子、监督位置与更新次数比较 CE 和选择性 RKL | 固定算力预算。高频模板和个别长任务不能独占监督 |
| 第 18–24 小时 | 锁定对照与候选，做配对开发评测、通用能力和长上下文回归 | 题目缺失、工具链不一致、基础设施错误均不发榜。焦点指标是每题奖励差、满分题与超时 |
| 若有第二天 | 先复核最有希望的候选，再对有独立验收的失败状态做第二轮 | 复测训练种子与推理采样。证据不足时保留上版服务，记录候选 |

## 排查配置

```bash
npm run build
npm run doctor -- --offline
node scripts/run-pi-source.mjs scripts/opd_replay.mjs --profile "$PROFILE"
```

前两条检查本仓库，第三条读取本地原生 Lightning 采样器 JSON。两者的配置入口不同。`doctor` 只输出预算与参数名。`auto-fold` 分别处理已经结束的用户轮和当前轮。以下是用于四轮任务的实验配置，默认跨轮预算仍为 2,000。

```json
{
  "historyMode": "auto-fold",
  "autoFoldBudgetTokens": 13500,
  "autoFoldTargetTokens": 9000,
  "autoFoldHardCapTokens": 14500,
  "autoFoldBackboneMaxTokens": 6000,
  "resultTokenBudget": 3000,
  "thinkingHistory": "full"
}
```

- 等价环境变量见 [.env.example](../.env.example)。`RWKV_AUTOFOLD_BACKBONE_MAX_TOKENS` 限制已压缩旧轮总量。超过时从最早的轮次开始丢弃。`0` 会丢弃全部旧轮。即使没有触及当前轮阈值，也会处理旧轮。
- 触发阈值、压缩目标和归档阈值分别是三种设置。只改触发阈值时，目标默认约为其三分之二，归档线默认高 1,000。近期工具对和系统提示会占空间。最终输出还受 `contextWindow - promptTokens` 限制。
- 单工具结果裁剪和旧轮折叠互相独立。放大上下文不会自动恢复已经裁掉的 read 内容。检查 spill 文件是否可读，重读后再编辑。`epoch` 参数只对对应模式生效，`working-set` 也读取保留对数和单结果限制。七工具实验避免启用增加工具的 `worklist`。
- 本仓库 `src/harbor.ts` 的续跑会校验请求策略指纹。无指纹的旧记录、预算或采样有变的记录会重新执行。为保留旧结果，为每个实验指定新输出目录。指纹不校验服务器权重和任务文件内容。外部 Harbor 需另行锁定运行镜像与配置。

可离线检查带 `_batonActor` 和 `piEnv` 的追问轨迹。脚本调用 Pi 的 `convertMessages` 转换每次学生决策之前的历史，避免把中止的回答当成完整历史。与采样时一样，使用锁定的 Pi 源码启动。脚本不执行轨迹动作。统计按规范化后的用户消息匹配，不能替代保存实际发送的每轮提示。

```bash
node scripts/run-pi-source.mjs scripts/opd_history.mjs "$TRACES" --include "$TRAIN_IDS" --exclude "$EVAL_IDS" > "$OUT/folding.json"
```

## 配对采集失败编辑现场

用 `scripts/opd_recovery.mjs` 检查模型能否在另一个编辑者改动文件后恢复。它复用本机原生 Pi 采集器及隔离工作区。每个 JSONL 对象包含唯一 `id`、单个 Python 文件名 `path`、用户要求 `prompt`、旧版源码 `initial` 和更新后的源码 `broken`。两份源码应当都有待修的缺陷，更新可以是局部变量重命名。先在隔离环境内确认两个版本都未通过行为断言、参考解通过，并将训练与留出任务按来源和功能分开。参考解与隐藏测试留在工作区之外。

```bash
for mode in clean stale; do
  node scripts/run-pi-source.mjs scripts/opd_recovery.mjs \
    "$TASKS" "$PROFILE" "$OUT/$mode" "$mode" 12
done
```

`clean` 从更新后的源码启动。`stale` 从旧版启动，若源码保持原样，首次 edit 执行前原子替换为新版，工具按真实内容返回结果。两组都保留实际请求、动作和文件快照，单题上限为 7 次请求。用 `changed`、工具返回和快照分别确认替换、报错与恢复。仅凭分组名称不能证明发生过错误。输出中可能含项目源码，按私有实验记录保存。

构造训练对时，确认新旧状态下目标文件实际一致，目标修改有当前可见内容支持，并用 Pi 重放修改和独立测试复核。比较相同动作、相同有效监督 token 的普通组与恢复组，只对正确动作计算损失。单列编辑后测试通过、最终完成、原样重试和跨类型回退。真实评测提示只能在评测侧用于诊断。

## 跨文件修复与结束判断

`project` 模式用两份文件做精确重命名。每行 JSONL 需要 `id`、`ext`、`prompt`、`files`、`expected` 和可选的 `conflict`。后三项按相对路径保存文件内容。`files` 与 `expected` 都包含两份待改源码和内容相同的 `check.py`。在隔离环境预验初始版本与冲突版本均失败，预期版本执行 `python3 -B check.py` 成功且只输出 `Both files match.`。检查脚本仅保存目标摘要。`expected` 留在宿主机。冲突题在首次符合条件的 edit 前，仅替换这次操作的文件。每题最多 10 次请求。

先按来源、题号和内容去重，另存独立留出集。采样和训练请用不同的输出目录。以下命令以 `$FIT` 保存待训练标签，`$DEV_IDS` 和 `$EVAL_IDS` 各含一组禁用 ID。

```bash
node scripts/run-pi-source.mjs scripts/opd_recovery.mjs "$TRAIN" "$PROFILE" "$OUT/student" project 16
python3 scripts/opd_decisions.py build "$TRAIN" "$OUT/student" "$FIT" \
  --exclude "$EVAL_IDS" --exclude "$DEV_IDS" --cap 24
sha256sum "$FIT/verified.jsonl"
node scripts/run-pi-source.mjs scripts/opd_recovery.mjs "$DEV" "$CANDIDATE_PROFILE" "$OUT/dev" project 16
python3 scripts/opd_decisions.py score "$DEV" "$OUT/dev" "$OUT/scores.json"
```

局部标签分为重读、修正、运行检查、结束回复。每题每类至多一条。`--cap` 是各类的行数上限。只有最近报错或重读结果提供了当前原文，且原文仍在提示中，才会生成修正动作。用原生 Pi 重放 edit 并核对文件，只有快照与参考一致才标注检查，检查成功才标注结束。统一屏蔽空思考前缀，训练只覆盖动作和停止标签。训练前核对 `selection.json` 中的来源和摘要，按 `train-manifest.json` 统计各类的活跃 token。

每个模型单独采集相同留出集，按题配对比较。`exact` 统计最终文件一致，`strict` 还要求两份文件均有正确的原生 edit 落盘、无 write、完成验证并正常结束。超预算或超时不能算严格通过。检查后只读操作不撤销验证，后续成功编辑或快照变更则必须重新验证。还应复测普通编辑、冲突编辑及不同类型修复。精确重命名只能检验这个流程，不能推断完整项目的功能测试成绩。

上述四类动作配方只供诊断。固定结束句可能诱发提前报喜。在新输出目录给 `build` 追加 `--omit-finish` 可在抽样后删除结束句，保持其余目标和顺序一致。此时总步数会减少。对照时还要看检查通过后能否结束，以及首次就改对但最终耗尽预算的题数。

## 验证接管动作与教师打分的贡献

在首次原生 edit 失败后保存学生实际收到的提示、错误回执和工作树。在相同状态分两路执行，一路学生自己继续，另一路教师直接 edit 或先 read 再 edit，随即交还给学生跑原项目测试。两路共用原来的请求预算。统计接管成功率时保留所有触发案例，包括无效提议。训练前按项目划分留出集，并在隔离环境独立回放每个入选编辑，确认修改前失败、修改后通过、测试和无关文件未变。教师的解释和最终答复不进监督。

`scripts/opd_paired.py` 消费上游已核验的修复轨迹。双文件任务可在第一处已修、第二处仍错时分叉，将前面的动作和错误回执保留为上下文，只监督剩余文件的一次正确编辑、复验和简短结束语。每条样本仍需在上游完成任务去重、完整工作树检查和原项目测试验收。

- `decisions.jsonl` 每行含 `id`、`mode`（自修 `collect` 或接管 `branch`）、`text`（Pi 完整渲染文本，不带末尾 EOD）和 `spans`。标签按顺序给出 `[起点, 终点, 类型, 执行者, 是否监督结束]`，采用 Python 字符下标，左闭右开。只标学生简短思考和报告、成功动作及学生验收命令。每行一次 edit，后接一次学生 bash。
- `edit-snapshots.jsonl` 每行含 `id, path, before, after`，与决策文件一一对应。`before` 取执行该次 edit 前的目标文件，`after` 取独立验收的正确文件。开启 `--edit-snapshots` 后，打包前先在当时的文件上检查每个 `oldText`，再通过 Pi 实际的编辑函数回放，要求结果与 `after` 完全相同。即使工具报告成功、测试通过，历史版本中出现过的旧文本也可能在编辑时已经失效。回放依赖本地锁定的 Pi 源码，兼容已独立回放的旧数据时可以省略此选项。
- `scores/<id>.json` 记录 `id`、全文 UTF-8 SHA-256 `source`、打分后缀起始字节 `offset`、后缀内连续字节区间 `ranges`、对应 `logp`、合并前后数量 `raw` 和 `combined`。将多 token 合并区间的下标全部列入 `skip`。教师只在学生自然语言内部、两端字节边界完全一致的单 token 上提供 RKL，logp 下限为 −2.5。其余已标位置用 CE。

```bash
python3 scripts/opd_paired.py --decisions "$RUN/decisions.jsonl" \
  --edit-snapshots "$RUN/edit-snapshots.jsonl" \
  --scores "$RUN/strict-scores" --output "$RUN/paired" --align "$ALIGN_DIR" \
  --vocab "$LIGHTNING/assets/rwkv_vocab_v20230424.txt" --context 8192
```

用 `paired.json` 核对三份输入的摘要和计数。固定基座、样本顺序、种子、优化器与步数。`ce.jsonl` 与 `opd.jsonl` 仅差教师 logp，比较两者可检验打分的贡献。`masked.jsonl` 在 OPD 基础上屏蔽教师工具动作及对应 EOS，保留教师改动后的工作状态和学生后续操作。它检验直接监督教师动作的价值，不能单独衡量引入接管数据的总收益。三组都可作为 Lightning 的 `--data` 输入，训练后复核实际活跃 token 数。不要通过只接受单动作的 `opd_cycle.py fit` 再次打包。

## 由多文件失败轨迹提取下一步

保留上面的 `collect` 与 `branch` 单文件验收规则。若需要监督中途动作，使用独立的 `decision` 模式。按仓库划分训练与留出任务，再派生整项目、带路径清单、分工执行等不同视图。同一仓库的不同视图与不同步骤都只算一个独立样本来源。

```bash
node scripts/run-pi-source.mjs scripts/opd_recovery.mjs \
  "$RUN/jobs.jsonl" "$RUN/profile.json" "$RUN/rollouts" wide 12
```

`wide` 的每条输入包含 `id`、`files`、`prompt`、`maxRequests`。每个 Pi 会话在独立的工作树中运行，原生七工具保持不变。训练采集和评测应使用不同项目。为比较拆分与整题，按项目限制请求总量。外层调度器要记录每组负责的路径，核验修改范围和实际差异，拒绝越界或未正常结束的提交，再合并和验证。单个会话的成功不能代替整个项目通过。

- 每个 `decision` 行只监督一个真实前缀后的决策。上游保留轨迹摘要、步号、源项目和完整提示。选择 `student` 时必须检查原始回复、工具回执和落盘状态。根据可见文件和独立验证器给出的确定性纠正标为 `reference`，只训练 CE。禁止把失败调用、编造的测试结果或另一个会话的后续消息作为正标签。
- 标签可以是一次搜索、读取、编辑、验证命令或简短交还。学生可附带一段短思考。并行 read 或 edit 使用同一个动作跨度，相邻工具调用用一个换行分隔，整轮以两个换行收尾，只训练一次 EOS。保持原始 Pi 的分词边界。每个 edit 只能改一个文件，批次内各文件独立。
- `end_target: 0` 监督当前 Assistant 轮结束。Pi 在工具轮结束后仍会执行动作，再把结果交给模型。子任务完成时需要另一个无工具回复。先独立核验范围、内容和测试要求，再标记 `finish`。仅在整题验收通过后才允许声称测试通过。
- 对确定性 `reference` 交还可选 `--finish-prefix`。记录 `prefix` 为实采提示 UTF-8 字节的 SHA-256，提示须以 `Assistant: <think` 结尾。打包器核验边界后，将紧跟提示的 `></think>\n` 和交还语一起做 CE，保留原来的单个结束标签。其余动作、学生短思考和 RKL 位置不变。该选项默认关闭。仅供交还消融。全量开启前必须测整题的实际验收率。仅增加分工任务的空思考监督，可能让整题执行者改完文件就直接汇报。
- 此模式需要 `--edit-snapshots`。每行如 `{"id":"case-step-3","changes":[{"path":"a.py","before":"old","after":"new"}]}`。按调用顺序放入当时的文件与正确结果，非编辑行使用空数组。打包器核对每次编辑的字面原文、去重后的路径、原生重放结果。上游仍需单独检查搜索命中、读取内容、测试输出与职责边界。
- 默认仅对学生自然语言内部的精确对齐位置使用 RKL。实验选项 `--action-rkl` 额外选择学生 read 或 edit 的 `path`、`oldText`、`newText` 中精确对齐的单词 token，排除带转义的字符串、标点和协议字段名。参考动作、工具结构、EOS 仍使用 CE。把两个选项的结果写到不同目录，再与纯 CE 对照。比较前展开到 token 级核对输入、监督掩码和 EOS 相同。切分位置改变时，两个 CE 文件的字节摘要可能不同。
- 评测至少分开统计自主定位、给定文件范围、分工后合并。记录读错路径后循环、编辑后越界、改完仍耗尽预算、未验收即结束等症状。另用原有单文件或双文件任务复测退化。模型选择以项目端到端结果为准，同时给出配对差异。

## 训练与验收边界

`scripts/opd_cycle.py` 需要 Linux 和 Python 3.11+。`run` 是小型单文件修复通路，依赖 bwrap、已构建的 rwkv-pi、锁定的 Pi 源码以及本地 `pipeline/collect-native-pi-baton.mjs`。采样器不在公开代码清单内。本机已经接入，其他持有相同采样器的机器可先用 `git apply --check scripts/native-pi-opd.patch` 检查兼容性，再应用该补丁。`baton`、`report` 和 `drift` 可单独使用。训练机还需 Lightning、PyTorch、RWKV 词表以及提供 `RWKVWorldVocab` 的 `opd_align.py`。

训练任务采用 JSONL，每行含 `id, prompt, broken, reference, tests`。当前修复器只处理 `core.py`，检查应来自受信任的题库，`tests` 中导入模块并断言行为。只把题面和初始文件暴露给模型。禁止将评测数据当训练源。排除文件按空白分隔 ID，内容近重复、仓库和同源模板仍需在上游剔除。

```bash
python3 scripts/opd_cycle.py --run "$OUT" run \
  --tasks "$TRAIN" --exclude "$EVAL_IDS" --exclude "$DEV_IDS" --profile "$PROFILE"
```

分步入口为 `prepare`、`collect`、`label`。只能在相同配置下续跑。脚本记录第二次请求经折叠后的提示，校验先 read 再原生 edit 的状态，使用 Pi 真实编辑实现重放。将错误动作留在 rejected 字段，无法判断的记录隔离。通过验收的学生动作或已验证的参考修改写入 `verified.jsonl`。此次输出只监督 edit 与结束标签。思考前缀经序列化，实际生成的 token 与采样 logp 尚未保存，不能用作 PPO 记录。

多轮历史数据另走 `baton`。只接受 `id, segments`，优先抽取错误后恢复的一个 edit。第一次只生成 `review.jsonl`。若有独立验证系统，在新目录传 `--receipts`，逐条核对轨迹摘要、段序号、实际折叠提示及摘要、学生与验收器摘要、初始失败、参考解通过、同状态回放通过和独立断言通过。脚本检查凭据字段和对应关系，凭据真实性由外部验收流程保证。工具返回成功本身不足以入训。

```bash
python3 scripts/opd_cycle.py --run "$REVIEW" baton --tasks "$MULTI" --exclude "$EVAL_IDS" --exclude "$DEV_IDS"
python3 scripts/opd_cycle.py --run "$APPROVED" baton --tasks "$MULTI" --exclude "$EVAL_IDS" --exclude "$DEV_IDS" --receipts "$PROOFS"
```

如需查找强模型接管后交回学生的记录，给这两次 `baton` 命令都追加 `--handoff-only`，输出另存。筛选要求轨迹标为 `takeover_full_pass`，学生单次 edit 有明确失败回执，教师在同一用户轮对同一路径用了不同的 edits 并收到成功回执，下一条用户请求前学生已接回。中间只允许 read、grep、find 和 ls。核对 `review.jsonl` 中的失败、纠正、接回段号和文件路径，单独核验用户要求。老师看到补读结果后的动作不能直接和补读前的失败动作组成同状态偏好对。旧轨迹若缺少实际折叠后的提示或现场快照，可用原题让新版学生重采。

训练机在独立目录读取 `verified.jsonl`。`DIGEST` 取自标注端已核准的 SHA-256。逐行检查连续分词、跨界 token 掩码、原生 edits 与最长上下文。默认一次数据遍历，NoRA rank/alpha 64，micro batch 1，chunk 256，末学习率为初始值三分之一。下列参数适合小规模动作验证。完整轨迹的混合 RKL 仍使用单独的打分与训练程序。

```bash
python3 scripts/opd_cycle.py --run "$FIT" fit --base "$BASE" --engine "$LIGHTNING" \
  --align "$ALIGN_DIR" --expected "$DIGEST" --gpu 3 --context 8192 --batch 4 --lr 3e-6
```

`evaluate` 调用外部 Harbor 的 `backends.pi.harbor_agent:PiRwkv`。预先在独立目录放 `panel.ids`，计划 JSON 包含相对数据集路径 `dataset`、并发 `concurrency`、`pi_label`、`pi_mount`、`reference` 和 `arms`。每组须指定服务模型名 `model`、本机服务根地址 `host` 和容器可达根地址 `container`，可统一指定 `sampling`。计划不含服务凭据。固定七工具和 30 步。相同配置可用 `report` 只重算结果。

多轮题先核对容器目录。当前 Harbor 在预构建镜像缺少 `environment/Dockerfile` 和 `environment/docker-compose.yaml` 时会把整个 `environment/` 上传到工作区，可能暴露后续指令并把源码放进多余的 `workspace/` 子目录。若该目录含 `turns.json` 或 `web.json`，本脚本会在启动或汇总前拦截这种配置。沿用题库的镜像与构建描述，在第一轮快照确认源码在预期路径，且没有后续指令或模拟网页数据。修复后换新运行目录重测，不能沿用旧分数。

```bash
python3 scripts/opd_cycle.py --run "$PANEL" evaluate --plan "$PLAN" --harbor "$HARBOR"
python3 scripts/opd_cycle.py --run "$PANEL" report --plan "$PLAN" --harbor "$HARBOR"
python3 -B -m unittest discover -s test -p test_opd_cycle.py
```

评测按题配对并保留平局，任务重抽样区间只刻画这组任务和已发生的推理结果。不同训练种子与重采样需要独立复测。脚本不切换线上权重。`drift` 依赖另行记录的冻结与更新轨迹，输出反事实裁剪率。`transfer` 是严格检查结构的实验分支，只有旧基座、旧微调和新基座的非目标权重完全相同时才允许试算。

## 用同一批原生动作测试裁剪与偏好学习

把策略测试接在已验证的**学生现场**之后。每个现场保存当时的用户约束、任务角色、模型输入、可见文件版本以及所有同状态分支。先冻结基座、留出项目和验收标准，然后再采样。只把独立复跑变绿的整条轨迹记作任务通过。文件字节一致、验收命令符合要求、回答符合交还要求，分别记录为三类局部证据。

### 选方法的依据

| 手中有的证据 | 优先验证的方法 | 在这条管线上的限制 |
| --- | --- | --- |
| 学生修对了，或教师接管一个动作后学生能继续 | 验证后模仿正确动作，保留恢复上下文。参考 [DAgger](https://arxiv.org/abs/1011.0686) 和 [自训练](https://arxiv.org/abs/2312.06585) | 同题成功轨迹去重。失败动作掩码。每个新基座都重采难点 |
| 同一批正确动作有准确的教师分数 | 与 CE 同输入、同掩码比较[在策略蒸馏](https://arxiv.org/abs/2306.13649)。也可在教师侧增加已验证参考信息，单独对照[上下文蒸馏](https://arxiv.org/abs/2602.12275) | 只给教师额外信息时须重新对齐。没有完整公共词表分布时，采样动作的分数差只是代理目标 |
| 同一文件状态有明确成功和失败 | [DPO](https://arxiv.org/abs/2305.18290) 或直接对正例做 CE | 需要相同前缀、相同职责和同一验收器。可行的替代命令、补读文件和截断样本应隔离。比较实际任务通过率和回答长度 |
| 学生能自己采出不同结果，且有真实行为概率 | [RLOO](https://arxiv.org/abs/2402.14740) 估计动作优势，再单独验证 [PPO-Clip](https://arxiv.org/abs/1707.06347) | 组内全对和全错没有相对信号。前者可保留少量正例，后者转给教师做局部接管。短程比较可以不建价值网络 |
| 多次执行有稳定奖励，能负担多次沙盒回放 | 先比较[组相对优化](https://arxiv.org/abs/2402.03300)与不做组内标准差缩放的版本，再考虑 [DAPO](https://arxiv.org/abs/2503.14476) 的动态选组或 [GSPO](https://arxiv.org/abs/2507.18071) 的序列比率 | 分别记录组内方差、长度与截断。检查[长度偏差和难度偏差](https://arxiv.org/abs/2503.20783)。同状态一轮动作的结论不能替代整条轨迹实验 |

### 概率和结束标记

- 采样使用完整分布，温度为 1，关闭惩罚，不做 top-k 或 top-p 截断。记录生成器的原始 token ID、对应 logp、模型哈希、发布版本和实际终止原因。保留真实采到的末尾 ID 0。跨词表教师分数和重新编码的字符串都不能替代学生行为概率。
- 先冻结权重，对同一批 token 做教师强制回放，测量更新前的比率漂移。不同 GEMM 选择、采样变换或精度配置都可能产生差异。再用独立的人工越界样本测试裁剪正负方向，隔离这批测试输入。
- 对每个采样位置令 `r = exp(new_logp - old_logp)`，最大化 `min(r*A, clip(r, 1-e, 1+e)*A)`。当 `A>0 且 r>1+e` 或 `A<0 且 r<1-e` 时该项梯度归零。其他位置的有符号交叉熵系数为 `r*A`。RKL 差值截断、梯度范数限制和负权重的软反似然均有不同作用。
- 一次采样、多次更新时，旧 logp 始终取自同一批采样。同步保存无比率裁剪的对照。DPO 则另算冻结参考模型与当前模型的整段动作 logp，引入同状态偏好间隔。记录真正的 DPO 损失，不用训练器打印的带符号 CE 代替。
- R17 实验从有效二元分组中各抽一正一负。组内有 p 个正例、q 个负例时，两条代表样本的权重分别为 `±p*q/(p+q-1)`，即两类留一优势分别求和。采样和筛选只代表保留下来的前缀及动作。不能据此估计原始策略在全部任务上的无偏收益。

### 独立核验 R17

`scripts/opd_policy.py` 读取冻结的 protocol、selected、samples、pairs 和 positive。它会重新拼装动作序列并检查正负方向、采样 logp 和末尾 ID 0。指定 `--arm` 和 `--trace` 后，还会逐个位置复算 GPU 的目标值和梯度系数。协议摘要从训练前的记录读取，避免校验时对改过的文件重新定基准。

```bash
python3 scripts/opd_policy.py "$RUN" --protocol-sha256 "$LOCK" --out "$RUN/local-replay.json"
python3 scripts/opd_policy.py "$RUN" --protocol-sha256 "$LOCK" --arm ppo \
  --trace "$RUN"/audit/ppo/fit-*/trace.bin --out "$RUN/check-ppo.json"
python3 scripts/opd_policy.py "$RUN" --protocol-sha256 "$LOCK" --arm pg \
  --trace "$RUN"/audit/pg/fit-*/trace.bin --out "$RUN/check-pg.json"
```

R17 的 GPU 目标函数只在独立实验可执行文件中启用。原版 `rwkv_nora_tune` 不识别这套数据语义，禁止把 `pairs.jsonl` 或 `positive.jsonl` 直接传给原版训练器。R18 的 CE 和选择性 RKL 仍使用标准训练器。
