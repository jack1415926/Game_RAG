# Game_RAG

面向游戏剧情研发人员的检索与创作辅助系统。输入问题或剧情截图，即可定位历史场景、角色经历与原始台词。仓库附带一个原创关卡和八张示意图，可在 API 配置为空时运行。

## 快速启动

需要 Python 3.12。在项目根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn game_rag.web:app --host 127.0.0.1 --port 8000
```

打开 [剧情档案](http://127.0.0.1:8000)。试试「谁主动取出了潮芯？」或点击「查询示例截图」。回答下方可核对原始台词并展开完整场景。接口文档在 [FastAPI Docs](http://127.0.0.1:8000/docs)。

安装依赖和首次取得 `o200k_base` 编码需要网络。编码文件默认缓存在 `artifacts/tokenizers/`，缓存就绪后，本地查询无需外部 API。Web 服务默认仅绑定回环地址，团队部署可接入已有内网鉴权。

## 命令行与验证

```powershell
.\.venv\Scripts\python.exe -m game_rag chunk --output artifacts/chunks.json
.\.venv\Scripts\python.exe -m game_rag query "水闸控制杆还在缓慢移动"
.\.venv\Scripts\python.exe -m game_rag query --image data/demo/images/AST_03_04_006.png
.\.venv\Scripts\python.exe -m game_rag evaluate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- 切分验收复现了 4 个 Parent、17 个 Child、3,736 tokens 和 13 条重叠对白。44 条原始记录可按场景恢复，每个 Child 均在 150–300 tokens 内。
- 本地评测通过与 Web 相同的回答链路运行 12 个标注查询，检查召回、角色及背景匹配、最终回答覆盖的场景、原文引用和证据不足提示。图片查询包含从演示参考图生成的缩放、亮度调整及压缩变体。可用 `answerable` 标注是否有答案，用 `answer_sections` 标注回答应覆盖的场景，用 `citation_character_ids` 标注引用的角色。这组演示用例用于回归验证。
- 用 `answer_contains` 标注回答正文应包含的全部事实短语。含此标注的用例单独计算 `answer_fact_accuracy`，并把事实检查计入 `answer_accuracy`。引文原样校验记录在 `citation_fidelity`。
- `POST /api/query` 接收表单字段 `question`、可选 `image`（PNG、JPEG 或 WebP，上限 8 MiB）、`top_k`（1–8）和 `scope`（`all`、`main`、`character_story`）。至少提供一个问题或一张图，也可直接把场景或台词 ID 填入 `question` 回查。角色参与查询返回完整匹配数 `participation_total`，回答和页面会标明只展示了前 `top_k` 条的情况。`GET /api/health` 显示已启用能力与分类统计，`GET /api/character-stories` 列出独立故事及其解锁元数据。

## 检索链路

| 路径 | API 留空 | 配置模型后 |
| --- | --- | --- |
| 文本 → 文本 | 精确台词匹配、BM25、角色和背景资料 | 文本 Embedding、独立 FAISS 索引 |
| 文本 → 图片 | 匹配资源说明与关联角色外观 | 视觉文本 Embedding → 视觉 FAISS |
| 图片 → 图片 | 依据颜色与布局找近似参考图 | 图片 Embedding → 视觉 FAISS |
| 图片 → OCR → 文本 | 本地中文 OCR 后匹配台词及 BM25 | OCR 文本 Embedding |

截图预检索并行组织角色、背景和台词线索。角色和背景各自排序，分别使用角色参考图及外观描述、背景参考图及环境描述。图片与描述共享视觉向量空间，原图路线只从图片条目召回。OCR 预检索按原句、BM25 和已启用的文本向量召回台词候选，正式检索复用这些候选参与 RRF。

RRF 合并后按输入使用文本重排或图片重排，再优先展示已有回答证据的场景。可选重排失败时沿用本地排序，`ranking` 返回 `text_rerank_fallback` 或 `visual_rerank_fallback`。AgentLoop 对弱命中、线索不一致和无命中最多做一轮补检，使用分句、近似台词及实体交集补充证据。仍然冲突或证据不足时保留可核对的候选场景并给出提示。默认用源场景摘要和原文引用组织回答。配置生成模型时，回答须选用给定证据中的完整原句并通过引用校验，校验失败时回退到本地回答。公开样图是原创示意图，离线视觉匹配适合近似参考图。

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
