import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const pi = fileURLToPath(new URL("./cli.js", import.meta.resolve("@earendil-works/pi-coding-agent/rpc-entry")));
const extension = fileURLToPath(new URL("../extensions/pi-model-scout.ts", import.meta.url));

test("Scout registers reasoning capabilities and Pi sends the chosen controls", async (t) => {
	const qwen = "unsloth/Qwen4-35B-A3B-GGUF";
	const otherGguf = "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M";
	const mlx = "unsloth/Qwen4-35B-A3B-MLX-4bit";
	const generic = "model-without-a-family-hint";
	const studioMetadata = "studio-model-without-a-family-hint";
	const toggle = "boolean-toggle";
	const disabled = "qwen4-disabled";
	const invalidMetadata = "plain-model";
	const studio = [
		{ id: qwen, owned_by: "unsloth-studio", quant: "UD-Q4_K_XL" },
		{ id: otherGguf, owned_by: "unsloth-studio" },
		{ id: mlx, owned_by: "unsloth-studio" },
		{ id: toggle, owned_by: "unsloth-studio", supports_reasoning: true, reasoning_style: "enable_thinking" },
		{
			id: studioMetadata, owned_by: "unsloth-studio", reasoning_style: "enable_thinking_effort",
			reasoning_effort_levels: ["high", "xhigh"],
		},
		{ id: disabled, owned_by: "unsloth-studio", quant: "Q4_K_M", supports_reasoning: false },
	];
	const portable = [
		{ id: qwen, owned_by: "vllm" },
		{ id: generic, supports_reasoning: true, reasoning_effort_levels: ["high", "xhigh"] },
		{ id: invalidMetadata, supports_reasoning: "false", reasoning_effort_levels: [false, "unknown"] },
	];
	const requests = [];
	const server = createServer(async (req, res) => {
		if (req.method === "GET") {
			const body = req.url === "/studio/v1/models" ? { data: studio }
				: req.url === "/portable/v1/models" ? { data: portable } : [];
			res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(body));
			return;
		}
		const parts = [];
		for await (const part of req) parts.push(part);
		const payload = JSON.parse(Buffer.concat(parts));
		requests.push(payload);
		const chunk = { id: "fixture", object: "chat.completion.chunk", created: 1, model: payload.model };
		res.writeHead(200, { "Content-Type": "text/event-stream" }).end(
			`data: ${JSON.stringify({ ...chunk, choices: [{ index: 0, delta: { content: "OK" }, finish_reason: null }] })}\n\n`
			+ `data: ${JSON.stringify({ ...chunk, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\n`
			+ "data: [DONE]\n\n",
		);
	});
	t.after(() => server.close());
	await new Promise((resolve, reject) => {
		server.once("error", reject);
		server.listen(0, "127.0.0.1", resolve);
	});
	const agentDir = await mkdtemp(join(tmpdir(), "scout-discovery-"));
	t.after(() => rm(agentDir, { recursive: true, force: true }));

	const run = (args, input) => new Promise((resolve, reject) => {
		const child = execFile(process.execPath, [pi, "--no-session", "-e", extension, ...args], {
			cwd: agentDir,
			env: { ...process.env, PI_CODING_AGENT_DIR: agentDir, PI_OFFLINE: "1" },
			timeout: 20000,
		}, (error, stdout, stderr) => {
			if (error) reject(new Error(stderr || error.message, { cause: error }));
			else resolve(stdout);
		});
		child.stdin.end(input);
	});

	const config = (route) => ({
		baseUrl: `http://127.0.0.1:${server.address().port}/${route}/v1`,
		apiKey: "fixture",
		api: "openai-completions",
		discoverModels: true,
	});
	await writeFile(join(agentDir, "models.json"), JSON.stringify({
		providers: {
			studio: config("studio"),
			portable: config("portable"),
			simple: { ...config("studio"), compat: { supportsReasoningEffort: false } },
		},
	}));
	const output = await run(["--mode", "rpc"], '{"id":"catalog","type":"get_available_models"}\n');
	const catalog = output.split("\n").filter((line) => line.startsWith("{")).map((line) => JSON.parse(line))
		.find((event) => event.id === "catalog");
	const find = (provider, id) => {
		const model = catalog.data.models.find((m) => m.provider === provider && m.id === id);
		assert.ok(model, `${provider}/${id} is registered`);
		return model;
	};
	const effortMap = (model) => Object.keys(model.thinkingLevelMap).filter((level) => model.thinkingLevelMap[level] !== null);
	const send = async (provider, model, effort) => {
		const output = await run(["--provider", provider, "--model", model, "--thinking", effort, "--no-tools", "--print", "Say OK"]);
		assert.equal(output.trim(), "OK");
		const { enable_thinking, reasoning_effort } = requests.at(-1);
		return { enable_thinking, reasoning_effort };
	};

	await t.test("legacy Studio GGUFs use the verified request format across publishers", async () => {
		for (const id of [qwen, otherGguf]) {
			const model = find("studio", id);
			assert.equal(model.reasoning, true);
			assert.deepEqual(effortMap(model), ["low", "high", "xhigh"]);
		}
		assert.deepEqual(await send("studio", qwen, "off"), { enable_thinking: false, reasoning_effort: undefined });
		for (const effort of ["low", "high", "xhigh"]) {
			assert.deepEqual(await send("studio", qwen, effort), { enable_thinking: true, reasoning_effort: effort });
		}
	});

	await t.test("capability metadata and the Qwen4 hint are independent of request format", async () => {
		const model = find("portable", qwen);
		assert.equal(model.reasoning, true);
		assert.equal(model.compat?.thinkingFormat, undefined);
		assert.equal(model.thinkingLevelMap?.xhigh, undefined);
		assert.equal((await send("portable", qwen, "high")).enable_thinking, undefined);
		assert.equal(find("studio", mlx).reasoning, true);
		assert.equal(find("studio", mlx).compat?.thinkingFormat, undefined);
		assert.equal(find("studio", disabled).reasoning, false);
		assert.equal(find("portable", invalidMetadata).reasoning, false);
		assert.equal(find("portable", generic).reasoning, true);
		assert.deepEqual(effortMap(find("portable", generic)), ["high", "xhigh"]);
		assert.deepEqual(effortMap(find("studio", studioMetadata)), ["high", "xhigh"]);
		assert.deepEqual(await send("studio", studioMetadata, "xhigh"), { enable_thinking: true, reasoning_effort: "xhigh" });
	});

	await t.test("boolean-only thinking advertises one on level and sends no effort", async () => {
		assert.deepEqual(effortMap(find("simple", qwen)), ["high"]);
		assert.deepEqual(effortMap(find("studio", toggle)), ["high"]);
		assert.deepEqual(await send("simple", qwen, "xhigh"), { enable_thinking: true, reasoning_effort: undefined });
	});
});
