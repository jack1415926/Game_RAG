# Game_RAG

面向游戏剧情研发人员的检索与创作辅助系统。输入问题或剧情截图，即可定位历史场景、角色经历与原始台词。仓库附带一个原创关卡和八张示意图，可在 API 配置为空时运行。

## 快速启动

需要 Python 3.12。在项目根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn game_rag.web:app --host 127.0.0.1 --port 8000
```

打开 [剧情档案](http://127.0.0.1:8000)。试试「谁主动取出了潮芯？」或点击「查询示例截图」体验带对白的水闸廊道截图。页面标记用于回答的场景，并提供原文引用。证据不足或线索冲突时，可展开候选场景核对。接口文档在 [FastAPI Docs](http://127.0.0.1:8000/docs)。

安装依赖和首次取得 `o200k_base` 编码需要网络。编码文件默认缓存在 `artifacts/tokenizers/`，缓存就绪后，本地查询无需外部 API。Web 服务默认仅绑定回环地址，团队部署可接入已有内网鉴权。

## 命令行与验证

```powershell
.\.venv\Scripts\python.exe -m game_rag chunk --output artifacts/chunks.json
.\.venv\Scripts\python.exe -m game_rag query "水闸控制杆还在缓慢移动"
.\.venv\Scripts\python.exe -m game_rag query --image data/eval/queries/QRY_03_04_002_DIALOGUE.png
.\.venv\Scripts\python.exe -m game_rag evaluate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- 切分验收复现了 4 个 Parent、17 个 Child、3,736 tokens 和 13 条重叠对白。44 条原始记录可按场景恢复，每个 Child 均在 150–300 tokens 内。
- 本地评测通过与 Web 相同的回答链路运行 12 个标注查询，检查召回、角色及背景匹配、最终回答覆盖的场景、原文引用和证据不足提示。图片查询包含从演示参考图生成的缩放、亮度调整及压缩变体。可用 `answerable` 标注是否有答案，用 `answer_sections` 标注回答应覆盖的场景，用 `citation_character_ids` 标注引用的角色。这组演示用例用于回归验证。
- 用 `answer_contains` 标注回答正文应包含的全部事实短语。含此标注的用例单独计算 `answer_fact_accuracy`，并把事实检查计入 `answer_accuracy`。引文原样校验记录在 `citation_fidelity`。
- `POST /api/query` 接收表单字段 `question`、可选 `image`（PNG、JPEG 或 WebP，上限 8 MiB）、`top_k`（1–8）和 `scope`（`all`、`main`、`character_story`）。至少提供一个问题或一张图，也可直接把场景或台词 ID 填入 `question` 回查。角色参与查询返回完整匹配数 `participation_total`，回答和页面会标明只展示了前 `top_k` 条的情况。`GET /api/health` 显示已启用能力与分类统计，`GET /api/character-stories` 列出独立故事及其解锁元数据。

### 扩展语料评测

[后续关卡《潮痕之外的第二道印记》](data/examples/fogtide_followup.json) 可与原关卡、独立角色故事共同加载。[16 道文本用例](data/eval/fogtide_expanded.json) 覆盖不同事件、调查阶段、资料范围和无答案问题。[2 道独立截图用例](data/eval/fogtide_expanded_images.json) 覆盖新旧画面相近的钟室及廊道，查询图采用独立生成的机位，文件对应关系见 [图片清单](data/examples/fogtide_image_prompts.md)。将 API 配置留空，在项目根目录运行以下命令复现离线评测。

```powershell
$expandedCorpus = "artifacts/expanded-corpus"
New-Item -ItemType Directory -Force -Path $expandedCorpus
Copy-Item -Path data/demo/fogtide.json, data/examples/fogtide_followup.json, data/examples/character_story.json -Destination $expandedCorpus
$expandedImages = Join-Path $expandedCorpus "images"
New-Item -ItemType Directory -Force -Path $expandedImages
Copy-Item -Path data/demo/images/*.png, data/examples/images/*.png -Destination $expandedImages
.\.venv\Scripts\python.exe -m game_rag --source $expandedCorpus evaluate --cases data/eval/fogtide_expanded.json
.\.venv\Scripts\python.exe -m game_rag --source $expandedCorpus evaluate --cases data/eval/fogtide_expanded_images.json
.\.venv\Scripts\python.exe -m game_rag --source $expandedCorpus evaluate --cases data/eval/fogtide_dialogue_images.json
.\.venv\Scripts\python.exe -m game_rag --source $expandedCorpus evaluate --cases data/eval/fogtide_dialogue_robustness.json
```

[5 道对白截图用例](data/eval/fogtide_dialogue_images.json) 核对游戏截图能否通过 OCR 定位原始场景并引用正确台词，覆盖新旧钟室、新旧廊道和修复后放行。
[8 道截图鲁棒性用例](data/eval/fogtide_dialogue_robustness.json) 覆盖 720p JPEG、半句裁切、通用词，以及文字和截图的线索一致与冲突。`evidence_status` 标注期望的证据状态，可用 `evidence_status_accuracy` 核对是否真正判为冲突。

无字幕截图的 [CLIP 对照脚本](scripts/probe_visual_ab.py) 会在同一批参考图上对比本地图像特征和本机真实视觉 Embedding，并加入 [2 张无答案图](data/eval/fogtide_visual_negatives.json)。把 [公开量化 ONNX 权重](https://huggingface.co/Xenova/clip-vit-base-patch32/blob/6ef1ebc/onnx/vision_model_quantized.onnx) 保存到本地后，复用上面的扩展语料目录运行。

```powershell
.\.venv\Scripts\python.exe -m scripts.probe_visual_ab --source $expandedCorpus --weights artifacts/visual-ab/clip-vit-base-patch32-vision-quantized.onnx
```

### 当前验收范围

在独立目录使用 Python 3.12 安装 `requirements.txt` 并启动 Web 后，38 项自动化测试全部通过。默认演示 12/12、扩展文本 16/16、对白截图 5/5、截图鲁棒性 8/8，已回答用例可回查原文。检索结果在页面标出「回答依据」和「候选」，线索冲突会单独提示。

无字幕且换机位的两道独立图片题在离线模式下均未定位到场景。视觉向量对照可召回相关参考图，确认剧情仍需原文、足够近似的参考图或其他独立证据。证据不足时，页面会提示补充带对白的截图或台词关键词。

## 检索链路

| 路径 | API 留空 | 配置模型后 |
| --- | --- | --- |
| 文本 → 文本 | 精确台词匹配、BM25、角色和背景资料 | 文本 Embedding、独立 FAISS 索引 |
| 文本 → 图片 | 匹配资源说明与关联角色外观 | 视觉文本 Embedding → 视觉 FAISS |
| 图片 → 图片 | 依据颜色与布局找近似参考图 | 图片 Embedding → 视觉 FAISS |
| 图片 → OCR → 文本 | 本地中文 OCR 后匹配台词及 BM25 | OCR 文本 Embedding |

截图预检索并行组织角色、背景和台词线索。角色和背景各自排序，分别使用角色参考图及外观描述、背景参考图及环境描述。图片与描述共享视觉向量空间，原图路线只从图片条目召回。OCR 预检索按原句、BM25 和已启用的文本向量召回台词候选，正式检索复用这些候选参与 RRF。

视觉向量分数用于召回和排序。对于无字幕截图，只有足够近似的参考图可以单独确认场景。对白或手输问题可提供独立证据，视觉相似度高的其他场景仍可作为候选展示。

OCR 只读到不足四个有效字符的短词，或同一片段精确命中多个场景时，这些文字仍可用于找候选。系统需依靠能定位到单个场景的对白、手输证据或足够接近的参考图来确认场景。

查询时，Embedding 限流、超时或返回无效向量会跳过对应的向量匹配，保留原文匹配、BM25、OCR 和本地图片匹配。响应中的 `embedding_fallbacks` 记录本次降级的路线和原因。索引构建仍直接报告模型或向量错误。

RRF 合并后按输入使用文本重排或图片重排，再优先展示已有回答证据的场景。可选重排失败时沿用本地排序，`ranking` 返回 `text_rerank_fallback` 或 `visual_rerank_fallback`。AgentLoop 对弱命中、线索不一致和无命中最多做一轮补检，使用分句、近似台词及实体交集补充证据。仍然冲突或证据不足时保留可核对的候选场景并给出提示。默认用源场景摘要和原文引用组织回答。配置生成模型时，回答须选用给定证据中的完整原句并通过引用校验，校验失败时回退到本地回答。公开样图是原创示意图，离线视觉匹配适合近似参考图。

问题以「调查开始时」「调查期间」「修复后」等阶段限定开头时，检索以场景里的阶段线索筛选原文。回复可从相应台词摘出本阶段的句子，引用仍保留完整台词。原文只有计划、待确认结果或其他阶段的行动时，保留候选并提示证据不足。

对需要补检的纯文本原因问题，本地检索还会寻找有明确原因陈述的台词，用同场相邻原文核对问题描述的各项现象。只有一个场景明显匹配时才采纳这条补检路线，并优先引用原因台词。

## 模型配置

默认保持 [`.env.example`](.env.example) 中 API 字段为空即可运行。需要接入时复制为项目根目录的 `.env`。各组 `URL`、`MODEL` 配对填写，使用需要鉴权的服务时填写对应 `API_KEY`。

| 配置组 | 实现的 HTTP 请求格式 |
| --- | --- |
| `TEXT_EMBED` | OpenAI-compatible `/embeddings`，可指向 Qwen3-Embedding-8B 服务 |
| `VISUAL_EMBED` | DashScope multimodal embedding，`input.contents` 接收文本或图片，可指向 `qwen3-vl-embedding` |
| `RERANK` | OpenAI-compatible `/reranks`，`results[].index`，可指向 `qwen3-rerank` |
| `VISUAL_RERANK` | DashScope multimodal rerank，可指向 `qwen3-vl-rerank`，支持无字幕截图 |
| `CHAT` | OpenAI-compatible `/chat/completions`，需返回含回答和引用 ID 的 JSON 文本 |

接入实际文本模型时，先安装 `requirements-model.txt`，将 `TEXT_TOKENIZER_PATH` 指向模型对应的本地 tokenizer 目录。然后执行 `python -m game_rag build-index` 并核对输出的编码来源和超范围块数。索引默认生成到 `artifacts/indexes/`，带资料及模型指纹。更新资料、图片或模型后重建索引并重启服务。视觉索引包含参考图和描述条目，升级到本版后需重新构建旧视觉索引。配置了端点且索引有效时才启用相应向量路线。

## 数据格式

默认语料为 [《无声的第七钟》](data/demo/fogtide.json)。`GAME_RAG_SOURCE` 接收单个剧情 JSON 或同时包含主线及独立故事 JSON 的目录。`GAME_RAG_IMAGES` 指定图片目录，命令行也可用 `--source`、`--images`。每个文件包含 `characters`、`environments` 和 `visual_assets`；主线文件另含 `chapter`、`stage`。图片与 `asset_id` 使用同名文件，默认从语料旁的 `images/` 目录读取。

- `stage.scenes[]` 保存完整场景。每个场景保存元数据和有序的 `dialogues[]`，每个记录包含全库唯一的 `line_id`、场景内递增的 `sequence_no`、`line_type`、`speaker_id` 和原始 `text`。
- 独立故事使用 `character_story`，含 `story_id`、`title`、`character_id`、`scenes` 和可选 `unlock`（如 `after_stage_id`、`note`）。它复用场景切分、索引、检索和引用，统计单列。解锁条件供研发查询，不限制档案访问。可用 Web 范围选择器或 CLI `--scope character_story` 查询。格式见 [独立角色故事样例](data/examples/character_story.json)。
- Child 只在同场景的完整对白或旁白之间切分。可用时复制上一块最后一条角色对白，原始与重叠 ID 各自保存。搜索文本加入章节、关卡、场景标题和说话人名称。原始资料可通过场景 ID 和台词 ID 回查。
- Yarn、Ink、CSV、Excel 等来源可以先转换为相同 JSON。真实剧情与截图可放在忽略目录 `private_data/`。评测标签可参照 [示例用例](data/eval/fogtide.json)，用 `evaluate --cases <文件>` 运行。

阶段顺序为仓库初始化、数据与切分、文本检索、截图检索、查询服务。架构参考 [KBrag-V6](https://github.com/jack1415926/KBrag-V6)。接口参考 [DashScope 多模态 Embedding](https://www.alibabacloud.com/help/en/model-studio/multimodal-embedding-api-reference) 与 [Qwen 重排](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/text-rerank-api)。
