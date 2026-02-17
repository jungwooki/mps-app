const path = require("path");
const express = require("express");
const multer = require("multer");
require("dotenv").config();

const OpenAI = require("openai");
const Tesseract = require("tesseract.js");
const sharp = require("sharp");

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.static(path.join(__dirname, "public")));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { files: 5, fileSize: 10 * 1024 * 1024 },
});

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

app.get("/api/health", (req, res) => res.json({ ok: true }));

async function ocrOneImage(buffer) {
  const processed = await sharp(buffer)
    .rotate()
    .resize({ width: 1800, withoutEnlargement: false })
    .grayscale()
    .normalise()
    .sharpen()
    .toBuffer();

  const result = await Tesseract.recognize(processed, "kor+eng", { logger: () => {} });
  return (result?.data?.text || "").trim();
}

app.post("/api/ocr", upload.array("files", 5), async (req, res) => {
  try {
    const files = req.files || [];
    if (!files.length) return res.json({ text: "" });

    let blocks = [];
    for (const f of files) {
      const isImage = ["image/png", "image/jpeg", "image/jpg", "image/webp"].includes(f.mimetype);
      if (!isImage) {
        blocks.push(`### [파일: ${f.originalname}]\n(현재는 이미지 OCR만 지원: ${f.mimetype})`);
        continue;
      }

      console.log("OCR 시작:", f.originalname);
      let text = "";
      try {
        text = await ocrOneImage(f.buffer);
      } catch (e) {
        console.log("OCR 실패:", f.originalname, e?.message || e);
        text = "";
      }
      console.log("OCR 완료:", f.originalname, "| length:", text.length);

      blocks.push(`### [파일: ${f.originalname}]\n${text ? text : "(텍스트 추출 실패/없음)"}`);
    }

    res.json({ text: blocks.join("\n\n").trim() });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "ocr_error", detail: err?.message || String(err) });
  }
});

// === 모델 출력에서 JSON만 안전하게 뽑기 ===
function extractPatternJson(modelText) {
  const marker = "===PATTERN_JSON===";
  const idx = modelText.indexOf(marker);
  if (idx === -1) return null;

  const tail = modelText.slice(idx + marker.length).trim();

  // tail의 첫 JSON 객체를 잡는다
  const m = tail.match(/\{[\s\S]*\}/);
  if (!m) return null;

  try {
    const obj = JSON.parse(m[0]);
    return obj;
  } catch {
    return null;
  }
}

app.post("/api/generate", upload.none(), async (req, res) => {
  try {
    const memo = (req.body?.memo || "").toString();
    const reportText = (req.body?.reportText || "").toString();

    if (!memo.trim()) return res.status(400).json({ error: "memo is required" });

    const systemPrompt = `너는 한의학 임상 차팅 보조 어시스턴트다.
목표: 메모와 검사 텍스트를 표준 차트 형식으로 매우 간결하고 누락 없이 정리한다.
단정 진단/과장 금지.`;

    const userPrompt = `다음 입력을 바탕으로 차트를 작성해.

[핵심 규칙]
- CC(#1, #2)는 '문제 리스트'다. 환자가 말한 증상 중 의미가 비슷한 것(같은 부위/같은 증상군/같은 사건)을 1개 문제로 묶어 요약한다.
- CC에는 '기존 차트 참조' 문구를 쓰지 말고, 새로 통합·요약해서 작성한다.
- CC를 제외한 항목은 기존 차트에 이미 있고 새 정보가 없으면 '기존 차트 참조'로 짧게 표기하라.
- 검사 텍스트가 있으면 '검사 결과 요약(업로드 기반)'에 핵심 수치/소견을 5줄 이내로 요약하고,
  숫자/단위가 애매하면 '확인 필요'로 표시하라.
- '한의 변증'은 기혈수 변증의 가능성을 더 명확히 보여주되, 추정임을 유지하라.

[검사 텍스트(사용자 확인/수정본)]
${reportText.trim() ? reportText : "없음"}

[메모]
${memo}

[통합 차트 형식]
CC >>
#1.
#2.

ROS >
頭面(안이비이)
食慾
消化
小便
大便
睡眠
精神
汗
부종/저림/위약 등 순환관련

脈, 변증 >

P/H(질환/수술/복약력) >
F/H(가족력) >
S/H(직업/환경/사회력) >

추정 KCD 진단명 >
한의 변증 >
치료 계획 및 권장 내원 빈도 >
예상 치료 기간 >
감별진단 >
의과 진단검사 추천항목(예) >

검사 결과 요약(업로드 기반) >
이상소견/주의(있으면) >

임상 스토리라인 >
- 위 내용을 바탕으로 자연스러운 서술형 5~7문장 이내.
- 제3자인 의사/한의사가 봐도 직관적으로 이해되게.
- 매우 간결.

[추가 출력 규칙: 레이다 차트용 점수]
- 아래 7개 항목의 "가능성 점수"를 0~100 정수로 산정하라:
  기허, 기체, 기역, 혈허, 어혈, 음허, 수체
- 최종 출력의 맨 마지막에 반드시 아래 마커와 JSON만 출력하라(다른 글 금지):
===PATTERN_JSON===
{"giheo":0,"giche":0,"giyeok":0,"hyeolheo":0,"eohyeol":0,"eumheo":0,"suche":0}
- JSON 키는 반드시 위와 동일(giheo,giche,giyeok,hyeolheo,eohyeol,eumheo,suche)로 한다.`;

    const completion = await client.chat.completions.create({
      model: "gpt-4.1-mini",
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
      temperature: 0.2,
    });

    const fullText = completion.choices?.[0]?.message?.content || "";

    const patterns = extractPatternJson(fullText);

    // 사용자에게 보여줄 텍스트는 JSON 마커 이전까지만
    const marker = "===PATTERN_JSON===";
    const visibleText = fullText.includes(marker)
      ? fullText.split(marker)[0].trim()
      : fullText.trim();

    res.json({
      text: visibleText,
      patterns: patterns || null,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "server_error", detail: err?.message || String(err) });
  }
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
