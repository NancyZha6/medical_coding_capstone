# CLH Evidence Auditor + Adaptive Controller, v1

这是 error analysis 之后的**运行时改进实验**。它从已保存的 Qwen3.8-27B thinking-disabled CLH Assign 结果接入，增加一轮 `audit -> routed tools -> correction`。原有四个 CLH agents、prompts、预测文件、gold-error-analysis 和 recovery 文件均不修改。

与之前实验的区别：之前用 gold 确定 FP/FN 后解释原因；这里先剥离 `targets`、gold evidence 和其他附带字段，**模型不知道 gold，也不知道 FP/FN**。已有 error-analysis 结果只用于设计通用策略，不作为本次个案输入或筛选依据。不能用已知出错 admissions 筛选运行对象。默认先跑按 manifest 排序的两份 development notes；完整开发集是 **355 notes / 183 admissions / 178 patients**。

## 为什么这样搭建

E01/E02/E05 合计约占先前解释组的 91.5%，因此一版优先覆盖：

- **Evidence Auditor**：对每个已有代码检查文本支持，同时扫描整份 note 的遗漏概念，重点关注历史、状态、长期用药信息及部位、侧别、急慢性、并发症。药物、检查或操作本身不自动证明诊断。
- **Adaptive Controller**：软件策略根据 issue 分流到不同工具，再由模型作受约束的保留/增删/替换/待审决定。它不是简单读取审计意见后任意重写整个列表。
- **确定性校验**：沿用固定官方 FY2022 April 1 库检查完整码；新增代码必须来自该 issue 的检索候选。每项修改保存旧码、新码、原文片段、原因、工具路径、规则出处和拒绝原因。

第一版**按单 note 审计/修正，再 admission union**。不向模型加入同 admission 的其他 notes，保持与原 note-level CLH 输入一致；也可同时比较 note/admission 指标。它不能利用跨 note 诊断推理，这属于以后需要独立评估的 admission-aware 扩展。

当前保存的 Assign 文件没有原四阶段的完整证据轨迹，因此此版从原文建立新的 source-passage 引用，不声称复用了不存在的内部证据，也不据此断言某一 CLH stage 是错误根源。第一版工具使用原文复查和独立官方库检索，不重新调用原四个阶段；以后若复用原 Locate/Verify，应作为可单独比较的动作加入。

| 问题 | 工具路径 | 允许的后续行为 |
| --- | --- | --- |
| E01 疑似遗漏 | 从临床概念检索官方描述和 Alphabetic Index | 有证据时添加候选码，否则待审 |
| E02/E04 支持或断言问题 | 复查引文、相邻片段及完整 note | 保留、明确不支持时删除，或待审 |
| E03/E05 概念或修饰错误 | 检索、比较相关候选及规则 | 有证据时替换，否则保留 |
| E06 规则问题 | 检索候选及相关 Tabular 祖先/通用规则 | 引用实际提供的规则后修正，或待审 |
| E07 完整码有效性 | 软件查固定 FY2022 库 | 默认过滤并单独记录；可设 `--validity-policy report` 仅报告 |
| 不确定、retain/review | retain_or_defer | 保留原结果，记录待审 |

E01–E06 在 Auditor 中是**疑似问题标签**，没有 gold 时不能当成已经证明的 FP/FN 分类。E07 由软件检查，不由模型猜测。没有编码顺序任务。

## 版本、文件与依赖

| 文件 | 用途 |
| --- | --- |
| `data.py` | whitelist 输入、patient split、note membership；不使用 `targets` |
| `reference.py` | 复用已固定的 FY2022 库；描述/Index 词法检索及规则出处 |
| `protocol.py` | 结构 schema、双向审计校验、工具分流、修改约束 |
| `client.py` | vLLM 调用、tokenize、逐阶段恢复、所有尝试的 usage |
| `run.py` | CLI、两个 agent、一轮停止、断点与状态统计 |
| `evaluate.py` | **单独的 gold-aware 评估入口**，模型运行不导入它 |
| `prompts/auditor.txt` | 无 gold 的 Evidence Auditor system prompt |
| `prompts/controller.txt` | 使用工具结果的一轮 Controller system prompt |
| `run.sh` | offline / preflight / run / retry / evaluate 便捷命令 |
| `tests/test_refinement.py` | 合成数据和 mock API 测试，不调用真实模型 |

使用原项目 `.venv/bin/python`。依赖 Pydantic 2、httpx、pyarrow 或 polars；复用现有只读 `gold_error_analysis` 的数据工具、码表加载器及 response/usage 检查。它们不会加载旧个案分析。不得删除这些被依赖的目录。

参考库固定 SHA256 为 `eb2eb45af875d7c6f2f4cba7ba651a5c86be9a53dc3bb1c6c84b09e4059889ff`，同之前的官方 FY2022 April 1 资源。检索不使用 gold、外部患者数据或在线 API，不依赖 Qdrant。此版词法检索是可控的第一版工具，不代表它已经优于原 CLH 检索器。检索不到不能证明没有合适的 code/规则；无法判断时保留并待审。

新增代码只能来自固定库的完整有效候选；旧码保持原字符串。默认完整码过滤是独立的低成本 ablation。Gold 中存在 header 标签，因此该规则与研究标签粒度并不完全等价；必须单列规则过滤的收益/误伤，不把它混成模型能力。

## 默认参数与运行边界

| 参数 | 设置 |
| --- | --- |
| served model / root | `qwen38-27b` / `/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B` |
| API | `http://127.0.0.1:6546/v1`；可用 `--base-url` 改变 |
| thinking / temperature / top_p / seed | false / 0 / 1 / 1 |
| server context | 至少 65,536，核对 `/models` |
| 输出预算 | 初始 4,096，上限 16,384，实际不超过 context - prompt - 64；至少保留 2,048 |
| 重试 | 每阶段每次 CLI 最多 3 次；仅 length 截断增加预算 |
| 并发 / 轮数 | 1 / 1 |
| 每份 note 的新调用 | 通常 1 次 Auditor + 最多 1 次 Controller；无 issue 或全部待审时跳过 Controller，校验重试另计 |
| 候选 / 审计问题 | 每 issue 最多 8 个候选；每 note 最多 12 个优先问题，非穷尽性保证 |
| 失败预算 | 本次调用 3 份 note 失败后停止继续发送；不无限重试 |

保留完整 note，不通过截断病历缩小上下文。规则正文按 ID 去重，只发送一次；引文由 source IDs 还原，不让模型重新抄写，以降低之前出现的引文校验失败。Controller 的输入依赖审计结果，因此在实际调用前单独 tokenize；初始 preflight 只能检查 Auditor，不能保证后续动态请求一定放得下。

证据存在、规则出处和完整码检查通过，不等于临床适用性已被独立证实。两个模型阶段的判断也可能相关；不能保证所有修改正确、所有潜在错误都被发现或模型绝不失败。

## 对照设计

同一批 notes、同一 patient split、同一 admission union：

1. **baseline**：原始 CLH，无新增模型调用。
2. **validity**：只做完整码过滤，无新增模型调用。
3. **audit**：只审计，最终 codes 保持原 baseline，可检查盲审问题及成本。
4. **controlled**：完整码过滤 + 一轮 audit/controller；默认。

一个 controlled 结果的独立 evaluator 会同时报告 baseline、validity、refined 三组性能；无需重新运行 baseline 或原 CLH。若要独立 audit-only 日志，用新目录增加 `--mode audit`。

评价同时记录 `corrected_FP`、`corrected_FN`、`new_FP`、`deleted_TP`，以及 P/R、micro-F1、active-label macro-F1、exact-match accuracy、预测/标注数量比。指定 `--clh-project-root` 时，还**直接调用原有 CLH `TrieClassificationMonitor`**，得到其全部七项指标（包括 specificity），保存在 `original_clh_monitor`；不更改其定义。无该选项时 specificity 为 null，不编造标签空间；精确集合计数和原 CLH 对未知预测码的过滤口径也可能不同，因此两套结果分开保存。

开发集用于设计、validation 用于方案选择，test 留到固定方案后。当前 manifest 是对已跑完整 baseline 的 cohort 进行 patient split；如实记录先前全量调试的接触范围，不能宣称已经被看过的 test 完全未接触。

## 上传与两-note pilot

在 **Mac**：

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_refinement_v1_20261116.tar.gz \
  yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

在**服务器已有空闲 tmux shell**（不需要再建窗口）：

```bash
cd /scratch/yz705/projects/CLH_reproduction
test ! -e clh_refinement && tar -xzf clh_refinement_v1_20261116.tar.gz
.venv/bin/python -m pytest -q clh_refinement/tests

OUT=$(mktemp -d /scratch/yz705/clh_refinement_dev_pilot_XXXXXXXX)
printf 'Pilot output: %s\n' "$OUT"
bash clh_refinement/run.sh offline "$OUT"

# 查询现有服务；不自动启动/重启，也不自行认定某张 GPU 空闲。
curl -fsS --max-time 10 http://127.0.0.1:6546/v1/models
bash clh_refinement/run.sh preflight "$OUT"
bash clh_refinement/run.sh run "$OUT"

# 只有这个独立评价步骤读取 targets/gold；模型请求中没有它们。
bash clh_refinement/run.sh evaluate "$OUT"
python -m json.tool "$OUT/summary.json"
python -m json.tool "$OUT/evaluation/evaluation.json"
```

如果端口不通，先查看 `tmux list-windows -t clh_benchmark`、GPU 和对应 server log，不重复启动服务。可复用已有 `gold_error_analysis/start_server.sh GPU PORT CONTEXT`，但只有在确认具体 GPU 空闲后才启动。新代码本身不会分配或释放 GPU。

若 pilot 有失败，先读 `records/*` 的 `error_kind` 和 `attempts/*`，不要直接启动全开发集。普通结构失败可用 `bash clh_refinement/run.sh retry "$OUT"`，已成功 Auditor 不会重跑。读取超时/未确认请求不会自动重复发送；先确认服务器请求已结束，再建立有明确关联的新实验，不覆盖原账本。若代码、prompt 或输入变动，则必须使用新目录。

## Pilot 通过后的完整 development 实验

先确认：全部 selected notes 已完成；没有缺失 usage；thinking 确认关闭；原文/代码修改引用可追溯；新增 FP 与误删 TP 已检查。两条 pilot 只验证流程，不足以证明收益。

```bash
FULL_OUT=$(mktemp -d /scratch/yz705/clh_refinement_dev_v1_XXXXXXXX)
printf 'Full development output: %s\n' "$FULL_OUT"
bash clh_refinement/run.sh offline "$FULL_OUT" --all-notes
bash clh_refinement/run.sh preflight "$FULL_OUT"
bash clh_refinement/run.sh run "$FULL_OUT"
bash clh_refinement/run.sh evaluate "$FULL_OUT"
```

不是重跑完整 560 notes，不重跑原四个 CLH 阶段。完整 development 实验是 355 notes，其他 split 不进入模型。改变输出预算/策略是新实验设置，不能混用旧输出目录。

## 输出与成本

- `config.json`：选择范围、代码/prompt/reference 指纹、生成参数、`gold_in_runtime=false`。
- `runtime_cases.json`：仅白名单 IDs、baseline predictions 和本次 evaluated notes；含受控临床文本，应留在授权服务器，不上传 GitHub。
- `records/<aid>.json`：最终 codes、Audit、工具结果及每项修改记录；保留 `aid/note_id/hadm_id/subject_id/split`。
- `predictions.json`：可供后续比较的结果列表及状态，不包含 gold。
- `attempts/`：每个阶段的原始响应、usage、预算、状态和耗时，包括失败尝试。
- `stages/`：成功阶段断点，带配置/响应指纹；恢复不重复计入已保存 usage。
- `sessions/`、`summary.json`：累计模型调用 tokens、缺失 usage、记录的会话时间、失败/未完成数。时间不包含全部服务启动和会话间空闲。
- `evaluation/`：独立 gold-aware 指标和 note/admission 配对修改 CSV；不作为模型输入。

失败 note 暂保留原 baseline 以做完整队列评价，并明确标记 `fallback_after_failure` 或 `not_run`，**不会冒充成功**，也不会从分母中消失。`complete_inference=false` 时不能说所有新 agent 均已成功执行。超时的未知 usage 不能当成 0。

所有新 tokens/time 单独记账，既不混入原 CLH 的成本，也不混入已完成的 gold-informed error analysis。相同源文件和 prompt 才允许原目录恢复；所有输出默认以仅当前用户可读的权限写入。

## 验证状态

2026-11-16：已做本地合成数据/mock API 测试和完整 development 的离线 membership 检查。尚未在实验服务器进行真实 LLM pilot，尚无新增 agent 的性能收益结论。完整测试数量及打包哈希见交付时的 `DELIVERY.json`。
