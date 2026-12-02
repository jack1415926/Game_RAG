"use strict";

const form = document.querySelector("#query-form");
const status = document.querySelector("#feedback");
const output = document.querySelector("#results");
const question = document.querySelector("#question");
const file = document.querySelector("#image");
const scope = document.querySelector("#scope");
const primary = form.querySelector(".primary");

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text != null) item.textContent = text;
  return item;
}

function card(title) {
  const panel = node("section", null, "result-card");
  panel.append(node("h2", title));
  output.append(panel);
  return panel;
}

function show(result) {
  output.replaceChildren();
  output.hidden = false;
  const answerSections = new Set(result.answer_section_ids);
  const hasAnswer = result.mode !== "insufficient";
  const answer = card(hasAnswer ? "检索回答" : "证据提示");
  answer.append(node("p", result.answer, "answer"));
  if (result.clues.ocr) {
    answer.append(node("p", "截图文字\n" + result.clues.ocr, "ocr"));
  }
  const candidates = [
    [result.clues.character_ids, result.character_names, "候选角色"],
    [result.clues.environment_ids, result.environment_names, "候选背景"],
  ];
  for (const [ids, names, label] of candidates) {
    if (ids.length) answer.append(node("p", label + " · " + ids.map(id => names[id]).join("、"), "ocr"));
  }
  if (result.clues.appearances.length) {
    const appearances = node("details");
    appearances.append(node("summary", "候选外观状态"));
    for (const item of result.clues.appearances) appearances.append(node("p", item.description, "small"));
    answer.append(appearances);
  }

  if (result.citations.length) {
    const citations = card("引用原文");
    for (const quote of result.citations) {
      const block = node("blockquote");
      block.append(node("p", quote.speaker + "：" + quote.text),
                   node("p", quote.section_id + " · " + quote.line_id, "small"));
      citations.append(block);
    }
  }

  if (result.sections.length) {
    const sections = card(hasAnswer ? "场景原文" : "候选场景");
    for (const scene of result.sections) {
      const entry = node("details");
      const location = scene.source_type === "character_story"
        ? ["角色故事", scene.story_title, scene.section_id]
        : [scene.chapter_title, scene.stage_title, scene.section_id];
      const role = answerSections.has(scene.section_id) ? "回答依据" : "候选";
      entry.append(node("summary", hasAnswer ? role + " · " + scene.title : scene.title),
                   node("p", location.join(" / "), "small"));
      if (scene.story_unlock?.note || scene.story_unlock?.after_stage_id) {
        entry.append(node("p", scene.story_unlock.note || "解锁关卡：" + scene.story_unlock.after_stage_id, "small"));
      }
      for (const line of scene.dialogues) {
        const block = node("blockquote");
        const speaker = line.line_type === "narration" ? "旁白" :
          result.character_names[line.speaker_id] || line.speaker_id;
        block.append(node("p", speaker + "：" + line.text), node("p", line.line_id, "small"));
        entry.append(block);
      }
      sections.append(entry);
    }
  }

  if (result.images.length) {
    const images = card(hasAnswer ? "关联图片" : "候选图片");
    const gallery = node("div", null, "gallery");
    for (const asset of result.images) {
      const figure = node("figure");
      const picture = node("img");
      picture.loading = "lazy";
      picture.src = "/api/assets/" + encodeURIComponent(asset.asset_id);
      picture.alt = asset.description;
      figure.append(picture, node("figcaption", asset.description));
      gallery.append(figure);
    }
    images.append(gallery);
  }
}

async function search(sample = false) {
  if (primary.disabled) return;
  primary.disabled = true;
  output.hidden = true;
  status.className = "feedback";
  status.textContent = "正在检索…";
  try {
    const fields = new FormData();
    fields.set("scope", sample ? "main" : scope.value);
    if (!sample && question.value.trim()) fields.set("question", question.value.trim());
    if (!sample && file.files.length) fields.set("image", file.files[0]);
    if (sample) {
      const preview = await fetch("/api/demo/dialogue");
      if (!preview.ok) throw new Error("示例截图不可用");
      fields.set("image", await preview.blob(), "scene-demo.png");
    }
    const response = await fetch("/api/query", {method: "POST", body: fields});
    const result = await response.json();
    if (!response.ok) {
      throw new Error(typeof result.detail === "string" ? result.detail : "请检查输入长度和截图格式");
    }
    show(result);
    if (result.evidence.status === "conflicting") {
      status.textContent = "线索冲突，请核对候选场景";
    } else if (result.mode === "insufficient") {
      status.textContent = result.sections.length ? "找到相似场景，证据不足" : "未找到足够证据";
    } else if (result.participation_total > result.sections.length) {
      status.textContent = "展示 " + result.sections.length + " / " + result.participation_total + " 个相关场景";
    } else {
      status.textContent = "找到 " + result.answer_section_ids.length + " 个有证据的场景";
    }
  } catch (error) {
    status.className = "feedback error";
    status.textContent = error.message;
  } finally {
    primary.disabled = false;
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  search();
});
for (const button of document.querySelectorAll("[data-question]")) {
  button.addEventListener("click", () => {
    question.value = button.dataset.question;
    question.focus();
  });
}
document.querySelector("#sample").addEventListener("click", () => search(true));

fetch("/api/health").then(response => {
  if (!response.ok) throw new Error();
  return response.json();
}).then(data => {
  const connection = document.querySelector("#connection");
  connection.textContent = (data.generation || data.text_vector || data.visual_vector ? "模型接入已启用" : "本地检索")
    + " · " + data.sections + " 个场景";
  document.querySelector("#examples").hidden = !data.demo;
  document.querySelector(".hero").classList.toggle("demo-hero", data.demo);
  scope.querySelector('[value="main"]').disabled = !data.main_sections;
  scope.querySelector('[value="character_story"]').disabled = !data.character_story_sections;
}).catch(() => {
  document.querySelector("#connection").textContent = "服务不可用";
});
