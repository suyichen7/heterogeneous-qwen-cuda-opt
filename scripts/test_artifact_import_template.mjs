import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const skillDir = "C:/Users/xyz/.codex/plugins/cache/openai-primary-runtime/presentations/26.614.11602/skills/presentations";
const { importArtifactTool, ensureArtifactToolWorkspace } = await import(
  pathToFileURL(path.join(skillDir, "scripts", "artifact_tool_utils.mjs")).href
);

const workspace = path.join(process.env.TEMP || "C:/Users/xyz/AppData/Local/Temp", "codex-presentations", "manual-qwen-cuda-ppt", "tmp");
await fs.mkdir(workspace, { recursive: true });
await ensureArtifactToolWorkspace(workspace);
const { FileBlob, PresentationFile } = await importArtifactTool(workspace);

const src = "C:/Users/xyz/Documents/New project/llm_cuda_optimization/outputs/template_ascii.pptx";
const out = "C:/Users/xyz/Documents/New project/llm_cuda_optimization/outputs/template_roundtrip_test.pptx";
const presentation = await PresentationFile.importPptx(await FileBlob.load(src));
console.log("slides", presentation.slides.items.length);
const pptx = await PresentationFile.exportPptx(presentation);
await pptx.save(out);
console.log(out);
