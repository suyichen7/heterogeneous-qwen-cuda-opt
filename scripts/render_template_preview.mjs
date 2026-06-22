import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const skillDir = "C:/Users/xyz/.codex/plugins/cache/openai-primary-runtime/presentations/26.614.11602/skills/presentations";
const { importArtifactTool, ensureArtifactToolWorkspace } = await import(
  pathToFileURL(path.join(skillDir, "scripts", "artifact_tool_utils.mjs")).href
);

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

const workspace = path.join(process.env.TEMP || "C:/Users/xyz/AppData/Local/Temp", "codex-presentations", "manual-qwen-cuda-ppt", "tmp");
await fs.mkdir(workspace, { recursive: true });
await ensureArtifactToolWorkspace(workspace);
const { FileBlob, PresentationFile } = await importArtifactTool(workspace);

const src = "C:/Users/xyz/Documents/New project/llm_cuda_optimization/outputs/template_ascii.pptx";
const outDir = "C:/Users/xyz/Documents/New project/llm_cuda_optimization/outputs/template_preview";
await fs.mkdir(outDir, { recursive: true });
const presentation = await PresentationFile.importPptx(await FileBlob.load(src));
for (const [index, slide] of presentation.slides.items.entries()) {
  const stem = `template-slide-${String(index + 1).padStart(2, "0")}`;
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await writeBlob(path.join(outDir, `${stem}.png`), png);
  const layout = await slide.export({ format: "layout" });
  await fs.writeFile(path.join(outDir, `${stem}.layout.json`), await layout.text(), "utf8");
}
const montage = await presentation.export({ format: "webp", montage: true, scale: 1 });
await writeBlob(path.join(outDir, "template-montage.webp"), montage);
console.log(outDir);
