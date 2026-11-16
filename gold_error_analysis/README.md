# Gold-informed CLH error analysis, version 2.1 — ICD-10-CM FY2022

v2.1 修复了官方规则元数据重复导致的输入膨胀，完整保留病历、规则原文和全部差异。详见 [CONTEXT_FIX.md](CONTEXT_FIX.md)。新输出目录必须使用 v2.1；不要覆盖旧结果。

本目录是一个独立实验：**先由 Python 确定 CLH 预测与 MDACE 标注的差异，再让模型结合原文解释并分类。**
输入是已保存的 Qwen3.8-27B thinking-disabled CLH 最终预测；不重新运行 CLH。
本目录不导入、不修改旧 `error_analysis/`，也不使用旧版模型分析结果。

## 研究方法与范围

1. 固定 patient-level development split。读取既有 manifest；检查患者不能跨 split。
2. 使用 baseline 实际评估的 ICD-10-CM notes 的 ID 集合。原始 notes parquet 可以有 604 份原文，但只取 manifest 对应的评估 notes；不加入同 admission 的其他 notes。
3. 在每个 admission 内，对各评估 note 的预测 codes 做去重并集 `P`，对同一批 notes 的 reference codes 做去重并集 `G`。
4. Python 计算 `FP=P-G`、`FN=G-P`，为每项分配固定 ID。这是相对 MDACE 标注的差异，不等于已独立确认的临床错误。
5. 在本版本中，先按官方码表自动处理无效 FP，再运行有限的附加码规则检查；这些条目从模型待解释列表中移除，最终仍合并到完整结果中。
6. `P=G` 的 admission 自动记为 `NA_no_code_difference`，不调用模型。这不证明每份 note 都正确，也不排除两组 codes 同时遗漏未标注的诊断。
7. 其余 admission 的模型输入包含 `[Original patient notes]`、`[CLH report]`、`[Ground-truth]`、`[Precomputed differences]`。一个请求包含该 admission 的全部**评估 notes**，保留 note 边界；不是逐 note 独立审查。最终统计单位与 admission-level 的 CLH code union 一致。
8. 每条 FP/FN 必须且只能解释一次。一个有依据的替换错误可将 FP 与 FN 合为一个解释组。模型不得增删差异、产生新的最终编码或编造内部 agent 的错误轨迹。
9. 模型可以指出 reference 可能不受当前原文支持；不强迫模型替 gold 寻找理由。无法确定原因时保留 `UNCLASSIFIED` 和明确的证据限制。

这是 mentor 所要求的有 ground-truth 的开发阶段事后分析。它不是独立错误检测器的评估，不是部署阶段 Analyzer Agent，不应把它的分类准确性或数量直接当成后者的性能。
模型看到了 gold **codes**，没有读取 gold evidence spans。当前 `[CLH report]` 是最终 code 集合与 note 预测来源，不包含内部 agent 推理记录。

已离线核对当前数据：

| 单位 | 数量 |
| --- | ---: |
| development admissions | 183 |
| baseline 评估 notes | 355 |
| 有至少一条 FP/FN 的 admissions | 181 |
| code union 完全一致的 admissions | 2 |
| FP code 条目 | 882 |
| FN code 条目 | 1,191 |
| 待解释差异条目 | 2,073 |

这些数字来自确定性比较，不是新的 LLM 分析结果。官方码表离线检查已将其中 79 条 FP 判定为不可直接使用的类别标题（E07）；其余 1,994 条差异待模型解释，未发现符合当前窄范围 E06 自动规则的项目。所有分类的最终统计需要完成新 inference。

## E01–E07 与计数方式

使用 E01–E07 七类错误；E07 现在表示无效编码，不表示排序错误。完整英文定义见 `prompts/system.txt`。

| 类别 | 含义与约束 |
| --- | --- |
| E01_MISSING_DIAGNOSIS | 漏掉有原文支持的 reference diagnosis；仅 FN |
| E02_UNSUPPORTED_CODE | 原文不支持的额外预测；仅 FP。仅不在 gold 中不能证明不受支持 |
| E03_WRONG_CLINICAL_CONCEPT | 临床概念错误；可结合相关 FP+FN |
| E04_ASSERTION_TEMPORAL_ERROR | 否定、历史、时间状态、不确定性等理解错误 |
| E05_WRONG_SPECIFICITY_MODIFIER | 同一概念的部位、侧别、急慢性、并发症等具体性错误 |
| E06_GUIDELINE_COMBINATION_ERROR | 组合码或附加码规则问题；区分窄范围程序检查与有官方出处的模型判断 |
| E07_INVALID_CODE | 仅 FP；由 Python 按官方 FY2022 完整码表及 valid/header 标志核查，不由模型猜测 |

`UNCLASSIFIED` 是“原因尚不能确定”的状态，不是新增的临床错误类别。
E06/E07 已接入官方 FY2022 April 1 资源。程序码表核查、条件性规则检查与模型判断分别统计，见下文。

### 官方 2022 资源与自动核查

参考库固定为 **ICD-10-CM FY2022 April 1 update**。码表、Tabular XML、Alphabetic Index XML 和指南属于同一更新版本，未使用其他年份的描述。
来源、SHA256 与编译库哈希见 `references/icd2022/manifest.json`；代码会校验固定哈希，资源缺失或变动时停止。

| 官方文件 | 作用 |
| --- | --- |
| [FY2022 order 文件](https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2022/icd10cm_order_2022.txt) | 95,528 个 code/header 条目，其中 72,750 个完整有效 codes；包含有效性标志与描述 |
| [FY2022 Tabular XML](https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2022/icd10cm_tabular_2022.xml) | 继承的章节、类别及具体 code 说明；useAdditionalCode、codeAlso、Excludes 等 |
| [FY2022 Alphabetic Index XML](https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2022/icd10cm_index_2022.xml) | 当前 codes 的疾病术语路径；最多显示六条精确 code 匹配，保留总匹配数 |
| [FY2022 April 指南](https://www.cms.gov/files/document/fy-2022-icd-10-cm-coding-guidelines-updated-02012022.pdf) | 四个通用规则段落，以及按当前差异 code 描述确定性检索的最多四个相关章节片段 |

本地历史代码的 MDACE adapter 指向官方 2022 目录，但没有取得服务器旧 XML 的字节快照，不能仅凭年份声称两者完全一致。
如需逐字节核对，可在**第一次配置新实验时**增加：

```bash
--baseline-icd-xml /scratch/yz705/projects/CLH_reproduction/data/medical-coding-systems/icd/icd10cm_tabular_2022.xml
```

该选项要求原 XML 与随包 FY2022 April XML 的 SHA256 相同；不同会停止，不能静默混用。若原文件不存在，请先定位原文件，不要创建空文件。
本分析相对于 benchmark 的 2022 code universe 检查，不按去标识化病历日期重新选择版本。

**E07：** Python 检查每条 FP，区分 `valid`、`nonassignable_header`、`not_in_fy2022` 和 `invalid_format`。只有后三种自动归为 E07；有效 code 不会因为不在 gold 中就被判为无效。查表时仅统一大小写、外围空格和规范小数点格式，原 P/G 与 FP/FN 字符串不变。
Gold codes 同样进入有效性审计，但无效的 gold FN 不会自动当成 CLH 的 E07；模型可记录 reference 问题或 UNCLASSIFIED。
无效 FP 的程序分类优先于模型替换配对；对应 FN 若仍存在，需要单独解释。这是明确的分类优先级，不代表解释组数就是独立临床原因的真实数量。

**E06 自动规则覆盖范围：** 目前只对共享于 P 和 G 的 E08.22、E09.22、E10.22、E11.22、E13.22、I12.0、I12.9 锚点，检查其官方 `useAdditionalCode` 的 CKD stage 指令。
必须同时满足：没有任何预测 N18 stage code、gold 提供指令范围内完整有效的 FN stage code、指令文本与已实现规则完全一致。冲突 stage、条件不明、无共享锚点、无效 gold 或其他规则均不自动确认。
此处 E08.22 等是**真实 ICD 诊断码**，不是错误类型编号。
这只确认在共享锚点和 reference 条件下的 code-set 一致性，不独立证明患者实际诊断。

**其余 E06：** 提供完整的相关 Tabular 祖先说明、Index 路径、通用及检索到的章节指南。模型必须引用当前请求中的有效规则 ID，并在有原文证据时解释适用条件。
Python 验证规则出处与证据 ID，不把“引用真实规则”当成“临床适用性已证实”。单独的 inclusion term 或 Excludes2 不能作为规则违反的依据。排序问题不在任务范围内。
检索不是整套指南的穷尽证明；无法确定时可以输出未确定，不强行改成已确认错误，也不要求再次人工查资料才能完成本轮 inference。

| `verification.status` | 解释 |
| --- | --- |
| `automated_code_validity_check` | Python 完成官方码表有效性核查（E07） |
| `automated_code_set_check` | Python 完成有明确前提的窄范围规则核查（E06），不独立确认临床诊断 |
| `rule_grounded_model_assessment` | 模型引用真实官方规则作判断，临床适用性仍为模型判断 |
| `model_assessment` | 根据病历解释差异的模型判断 |

为了控制输入体积，模型接收按 rule ID 索引的规则行（kind、owner、全文）和 code-check 行，列名只声明一次。XML 路径、URL 和哈希留在审计中，不重复塞入模型输入；所有规则 ID 和原文都保留。

每组保存 `rule_evidence`：原文规则、官方 URL、源文件 SHA256、XML 位置或 PDF 页码/字符偏移。模型不能自行输出 E07；模型 schema 只允许 E01–E06 或 UNCLASSIFIED。
`taxonomy_counts.csv` 同时按上述检查方式分列。`precomputed_automatic_issue_counts` 是模型运行前已完成的检查数，不应再次加到最终分类总数中。

例如，一个 E05 错误用一条 FP 和一条 FN 表示：统计为 **1 个解释组、2 个差异条目、1 个 admission**。
各类别的 `unique_admissions` 可以重叠，不能相加作为总 admissions。
自动验证保证结构、差异覆盖和引用来源正确；不能自动证明模型的临床归因正确。

## 代码与依赖

| 文件 | 用途 |
| --- | --- |
| `icd2022.py` | 固定版本码表检查、相关规则与章节检索、窄范围自动附加码规则 |
| `build_icd2022.py` | 从固定哈希的官方源文件构建参考库；仅构建时需要 pypdf |
| `references/icd2022/` | 压缩参考库与版本/来源/哈希清单 |
| `data.py` | ID、split、评估 note 集合校验；code unions 与 FP/FN；完整原文片段目录 |
| `protocol.py` | 七类错误的 schema、每项恰好一次的覆盖校验、原文证据恢复 |
| `start_full.py` | 继承旧输入设置、新建完整实验，并在 preflight 通过后才启动 inference |
| `run.py` | 独立 CLI、preflight、inference、重试、断点、环境与版本快照 |
| `report.py` | 从原始 API 响应重新校验结果，导出分类、tokens 和时间统计 |
| `prompts/system.txt` | 背景、输入、七类定义、归因原则和输出格式 |
| `prompts/user.txt` | 病历、CLH 输出、gold 和已知差异的输入模板 |
| `start_server.sh` | 可选服务器启动器；只有指定 GPU 空闲且端口未占用才启动，不停止已有服务 |
| `tests/test_gold_analysis.py` | 合成数据与 mock API 验证，不使用真实患者数据调用模型 |

在项目根目录使用既有 `.venv/bin/python`。需要 Python 3.10+、Pydantic 2、httpx，以及 polars 或 pyarrow 之一；现有 server 环境满足时不必安装。

```bash
.venv/bin/python -c 'import pydantic, httpx, polars; print(pydantic.__version__, httpx.__version__, polars.__version__)'
# 仅在依赖缺失时执行；不升级已有项目环境：
# .venv/bin/python -m pip install -r gold_error_analysis/requirements.txt
```

## 上传到服务器

打包文件包含代码、prompts、测试、说明及压缩后的官方 2022 参考库，不含患者数据、分析结果或旧实验。服务器运行时不需要下载资源，也不需要安装 PDF 解析器。
在 **Mac 本地 Terminal**：

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_gold_error_analysis_v2_1_icd2022.tar.gz \
  yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

在 **服务器**：

```bash
cd /scratch/yz705/projects/CLH_reproduction
test ! -e gold_error_analysis && tar -xzf clh_gold_error_analysis_v2_1_icd2022.tar.gz
```

这一步首次安装要求目标 `gold_error_analysis` 不存在，避免覆盖正在使用的版本。
若已经安装，确认没有新版分析进程正在运行后，可使用以下带备份的更新步骤；它不改旧 `error_analysis`、数据或运行结果：

```bash
bash <<'SH'
set -euo pipefail
cd /scratch/yz705/projects/CLH_reproduction
test -f clh_gold_error_analysis_v2_1_icd2022.tar.gz
if pgrep -u "$(id -u)" -f '[p]ython.*gold_error_analysis[.]run' >/dev/null; then
  printf 'STOP: gold_error_analysis is running; do not replace its code.\n'
  exit 1
fi
if [ -e gold_error_analysis ]; then
  mv gold_error_analysis "gold_error_analysis_backup_$(date +%Y%m%d_%H%M%S)"
fi
tar -xzf clh_gold_error_analysis_v2_1_icd2022.tar.gz
SH
```

## 当前 server 与参数

默认连接现有 `http://127.0.0.1:6546/v1`，不自动启动或重启服务。
CLI 会核对 served model `qwen38-27b`、模型 root `/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B` 和服务声明的 context 至少 65,536。

| 参数 | 默认值 |
| --- | --- |
| temperature / top_p / seed | 0 / 1 / 1 |
| thinking | `chat_template_kwargs.enable_thinking=false`，发现 thinking 响应即停止本次运行 |
| 输出结构 | vLLM `structured_outputs.json`；差异 ID 和证据 ID 使用当前请求的有限枚举 |
| 初始输出预算 | 8,192 tokens |
| 输出上限 | 30,000 tokens |
| 总上下文保护 | 实际服务 context − 当前完整输入 token 数 − 64，且至少预留 2,048 输出 tokens |
| 重试 | 每 admission、每次调用 CLI 最多 3 次；仅 `finish_reason=length` 才增加输出预算 |
| 并发 | 1，逐 admission；成功即落盘 |
| 请求超时 | 1,800 秒；读取超时停止，不自动重复发送可能仍在运行的请求 |
| 缓存/恢复 | 不调用旧结果或旧缓存；同一新实验已验证成功的 records 在恢复时跳过 |

preflight 只核对模型和 tokenize，不做生成。输入不截断；若有 admission 放不下则在生成前停止。
校验失败的重试给出覆盖或引用诊断，不通过提高 temperature 来改变实验设置。
这些规则减少可预防失败，但不能保证模型为每个差异给出确定、正确的临床解释。

服务未运行时，先核对 `nvidia-smi` 与已有 tmux windows；仅对实际空闲 GPU 使用可选 `start_server.sh GPU PORT CONTEXT`。
不要向正在运行推理的窗口输入启动命令，也不要因为连接失败就重复启动服务器。

## 先跑两个 admissions

以下命令全部在服务器项目根目录、**已有空闲 tmux shell** 运行，不必再创建窗口。

```bash
cd /scratch/yz705/projects/CLH_reproduction
PREDICTIONS=/PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json
NOTES=/scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet
MANIFEST=/scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv
PILOT=$(mktemp -d /scratch/yz705/clh_gold_error_pilot_v2_1_icd2022_XXXXXXXX)
printf '%s\n' "$PILOT" > /scratch/yz705/clh_gold_error_pilot_v2_1_icd2022_latest.txt

.venv/bin/python -m gold_error_analysis.run \
  --predictions "$PREDICTIONS" --notes "$NOTES" --manifest "$MANIFEST" \
  --output-dir "$PILOT" --dry-run

curl -fsS --max-time 10 http://127.0.0.1:6546/v1/models
.venv/bin/python -m gold_error_analysis.run --output-dir "$PILOT" --preflight-only
```

确认 preflight 没有 `needs_larger_context`、model root 正确后再运行：

```bash
.venv/bin/python -u -m gold_error_analysis.run --output-dir "$PILOT"
.venv/bin/python -m gold_error_analysis.run --output-dir "$PILOT" --report-only
.venv/bin/python -m json.tool "$PILOT/summary.json"
```

默认 pilot 是按 admission ID 排序的前两个 development admissions，不是两份 notes。
需要指定 development admission 时，新建输出目录并在首次运行传入 `--admission-ids ADMISSION_ID`（将 ADMISSION_ID 替换为 manifest 中的 development ID）；不能同时用 `--all-development`。

## 从已有 v2 配置安全启动完整 development set

如果已经有 v2 pilot 或完整 run 的 config.json，可以直接继承其中的输入路径和自定义参数：

```bash
.venv/bin/python -u -m gold_error_analysis.start_full \
  --previous-run /scratch/yz705/clh_gold_error_development_v2_icd2022_kYEV35BS \
  --run
```

它新建 v2.1 完整 development 输出目录，先离线初始化，再用真实 server tokenizer 做 preflight。只有通过才启动 inference；不复制旧结果或旧成本。可将 previous-run 替换为其他已有的 v2/v2.1 目录。省略 --run 时不启动 inference。

## 再跑完整 development set

pilot 通过后，完整实验使用**新目录**，不把 pilot tokens 混入完整实验。
同一批输入变量仍需存在；若换了 shell，重新设置上述 PREDICTIONS、NOTES、MANIFEST。

```bash
FULL=$(mktemp -d /scratch/yz705/clh_gold_error_development_v2_1_icd2022_XXXXXXXX)
printf '%s\n' "$FULL" > /scratch/yz705/clh_gold_error_development_v2_1_icd2022_latest.txt

.venv/bin/python -m gold_error_analysis.run \
  --predictions "$PREDICTIONS" --notes "$NOTES" --manifest "$MANIFEST" \
  --output-dir "$FULL" --all-development --dry-run
.venv/bin/python -m gold_error_analysis.run --output-dir "$FULL" --preflight-only
```

preflight 通过后：

```bash
.venv/bin/python -u -m gold_error_analysis.run --output-dir "$FULL"
.venv/bin/python -m gold_error_analysis.run --output-dir "$FULL" --report-only
.venv/bin/python -m json.tool "$FULL/summary.json"
```

预计完成情况：`completed_admissions=183`、`deterministic_NA_admissions=2`、`covered_difference_items=2073`、`failed_or_incomplete=0`、`invalid_records={}`。当前真实数据仍有 181 个 admissions 需要模型解释；全部完成时，模型处理数＋NA 数＋纯程序检查处理数应为 183。
这是验收条件，不是已经获得的 inference 结果。`UNCLASSIFIED` 可以是完整、诚实的分析结果，但仍需要人工审查。

`--dry-run` 完全离线，所以 `completed_admissions=0`、`not_attempted_admissions=183` 正常；此时 `failed_or_incomplete` 表示尚未完成，不代表已发生 183 次模型失败。

## 恢复、重试与重新统计

新 shell 可以从保存的路径恢复，不依赖之前的环境变量：

```bash
FULL=$(cat /scratch/yz705/clh_gold_error_development_v2_1_icd2022_latest.txt)
.venv/bin/python -m gold_error_analysis.run --output-dir "$FULL" --report-only
.venv/bin/python -m json.tool "$FULL/summary.json"
```

确认服务正常后：

```bash
# 默认跳过已成功项及已尝试失败项，只处理尚未尝试项。
.venv/bin/python -u -m gold_error_analysis.run --output-dir "$FULL"

# 显式重试未完成项；已验证成功的 admission 不重跑。
.venv/bin/python -u -m gold_error_analysis.run --output-dir "$FULL" --retry-failed
```

不要同时启动两个进程写同一输出目录；目录锁会阻止并发写入。
修改了代码、prompt、参数或所选输入后必须用新目录，不能把不同方法的结果悄悄混起来。
本版本的方法标识为 `gold_informed_known_difference_classification_v2_1_icd2022`；升级后请为 inference 新建输出目录，不要恢复旧版本的输出目录。
`config.json` 冻结所选 admission 的输入 hash、代码 hash、prompt hash、参数和 cohort；`environment.json` 保存依赖版本。

## 输出、tokens 与时间

所有文件保存在你指定的 `$PILOT` 或 `$FULL`，不写回 baseline experiment folder。

| 文件 | 内容 |
| --- | --- |
| `official_reference_manifest.json` | 本次实验使用的官方版本与文件哈希 |
| `automatic_reference_checks.json` | 模型调用前的程序核查结果及剩余差异 ID |
| `code_validity_audit.csv` | 全部 P/G codes 的有效性检查、角色与格式归一化记录 |
| `baseline_differences.csv` | inference 前确定的每条 FP/FN |
| `input_membership.json` | 每个 admission 实际读取的 evaluated note IDs |
| `evaluated_identifier_manifest.csv` | 本次选择的 aid、note_id、hadm_id、subject_id、split；patient ID 不发给模型 |
| `results.jsonl` / `records/` | 验证通过的完整结果，含证据片段、原 note ID、字符偏移与来源 |
| `difference_classification.csv` | 每条差异一行；分类、解释、group ID、是否完成 |
| `admission_summary.csv` | 每 admission 的 FP/FN、解释组和完成状态 |
| `taxonomy_counts.csv` | 每类解释组数、unique admissions、FP/FN 条目数 |
| `summary.json` / `validation_report.json` | 总统计、未完成 ID、校验结果 |
| `attempts/` / `raw_responses.jsonl` | 成功与失败尝试、实际预算、原始 API 响应、usage；重新统计不会抹掉失败成本 |
| `catalogues/` | 精确原文片段与有限证据 ID 的映射 |
| `preflight_plan.json` | 当前待请求 admission 的输入长度、预算与 context 风险 |
| `sessions/` | 每次 inference/preflight 的时间；可用时保存服务 metrics 前后快照 |
| `system_prompt.txt` / `user_template.txt` | 本次实验冻结的 prompts |

`tokens_this_experiment_all_attempts` 累加本次新实验中所有成功、失败 API 尝试的完整 usage，**不含**旧版 error analysis 或原始 CLH 的成本。
若 `sent_attempts_without_usage>0`，tokens 只是已记录部分，不能宣称准确总量；完整 raw 响应仍保留。
`inference_session_wall_seconds_sum` 累加实际 inference CLI 会话时间，含重试等待与推理时的 preflight，不含两次运行之间的空闲时间、离线报告或单独 preflight；preflight 单独列出。
若进程被强制终止，`unfinished_sessions` 会提示，未记录的尾部时间/usage 不能按零估计。

CSV 的 `unique_admissions` 与 `issue_groups` 对所有 assessment 状态统计。报告时同时使用 `verification_status_counts`，区分程序检查与模型判断；`supported` 不等于独立临床核实。未确定原因可以是完整分析结果，不强制要求人工处理后才能完成运行。
代码与 prompts 可以单独提交 Git；运行目录包含病历及 reference 信息，应留在获授权的数据环境中。

## 离线测试

```bash
python -m pytest -q gold_error_analysis/tests
```

测试覆盖 split/notes 范围、gold 输入、FP/FN 一次覆盖、替换分组、证据枚举、截断预算、断点与失败 token 累计。
开发时还用当前真实文件完成了 183-admission 的离线 cohort 核对；未在本机调用 GPU 模型。

测试还覆盖官方 code/header 区分、无效 FP 自动完成、自动与模型结果合并、窄规则适用边界、规则 ID 校验、相关章节检索、资源漂移及原 XML 哈希不匹配。

如需重建公开参考库（通常无需执行），在单独构建环境安装 `requirements-build.txt`，然后运行：

```bash
python -m gold_error_analysis.build_icd2022 --source-dir /tmp/icd2022_sources --download
```

只下载固定官方文件并核对固定 SHA256。重建结果仍需匹配运行时代码固定的 snapshot 哈希；修改参考库需要创建新的方法版本及输出目录。
