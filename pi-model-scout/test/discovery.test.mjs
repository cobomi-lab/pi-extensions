import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const pi = fileURLToPath(new URL("./cli.js", import.meta.resolve("@earendil-works/pi-coding-agent/rpc-entry")));
const extension = fileURLToPath(new URL("../extensions/pi-model-scout.ts", import.meta.url));

test("Scout offers and sends Qwen4 effort on the Unsloth GGUF route", async (t) => {
	const id = "unsloth/Qwen4-35B-A3B-GGUF";
	let request;
	const server = createServer(async (req, res) => {
		if (req.method === "GET") {
			const catalog = req.url === "/v1/models" ? { data: [{ id, owned_by: "unsloth-studio" }] }
				: req.url === "/other/v1/models" ? { data: [{ id }] } : [];
			res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(catalog));
			return;
		}
		const chunks = [];
		for await (const chunk of req) chunks.push(chunk);
		request = JSON.parse(Buffer.concat(chunks));
		const response = { object: "chat.completion.chunk", model: id, choices: [{ index: 0, delta: { content: "OK" }, finish_reason: "stop" }] };
		res.writeHead(200, { "Content-Type": "text/event-stream" }).end(`data: ${JSON.stringify(response)}\n\ndata: [DONE]\n\n`);
	});
	t.after(() => server.close());
	await once(server.listen(0, "127.0.0.1"), "listening");
	const dir = await mkdtemp(join(tmpdir(), "scout-discovery-"));
	t.after(() => rm(dir, { recursive: true, force: true }));
	const base = `http://127.0.0.1:${server.address().port}`;
	const config = { baseUrl: `${base}/v1`, apiKey: "fixture", discoverModels: true };
	await writeFile(join(dir, "models.json"), JSON.stringify({ providers: {
		studio: config,
		toggle: { ...config, compat: { supportsReasoningEffort: false } },
		other: { ...config, baseUrl: `${base}/other/v1` },
	} }));

	const run = (args, input) => new Promise((resolve, reject) => {
		const child = execFile(process.execPath, [pi, "--no-session", "-e", extension, ...args], {
			cwd: dir,
			env: { ...process.env, PI_CODING_AGENT_DIR: dir, PI_OFFLINE: "1" },
			timeout: 20000,
		}, (error, stdout, stderr) => error ? reject(new Error(stderr || error.message)) : resolve(stdout));
		child.stdin.end(input);
	});
	const output = await run(["--mode", "rpc"], '{"id":"catalog","type":"get_available_models"}\n');
	const catalog = output.split("\n").filter((line) => line.startsWith("{")).map((line) => JSON.parse(line))
		.find((event) => event.id === "catalog");
	const model = (provider) => catalog.data.models.find((m) => m.provider === provider && m.id === id);
	assert.equal(model("studio").reasoning, true);
	assert.deepEqual(model("studio").thinkingLevelMap, { minimal: null, medium: null, xhigh: "xhigh" });
	assert.deepEqual(model("toggle").thinkingLevelMap, { minimal: null, medium: null, low: null });
	assert.equal(model("other").reasoning, true);
	assert.equal(model("other").compat?.thinkingFormat, undefined);

	for (const [provider, level, enabled, effort] of [
		["studio", "xhigh", true, "xhigh"], ["studio", "off", false, undefined], ["toggle", "xhigh", true, undefined],
	]) {
		const result = await run(["--provider", provider, "--model", id, "--thinking", level, "--no-tools", "--print", "Say OK"]);
		assert.equal(result.trim(), "OK");
		assert.equal(request.enable_thinking, enabled);
		assert.equal(request.reasoning_effort, effort);
	}
});
