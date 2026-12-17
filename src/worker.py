import json
from urllib.parse import urlparse
from workers import WorkerEntrypoint, Response
from js import fetch, Object
from pyodide.ffi import to_js


def _to_js_obj(data: dict):
    return to_js(data, dict_converter=Object.fromEntries)


def _json_response(payload: dict, status: int = 200, cache_sec: int = 0) -> Response:
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    }
    if cache_sec > 0:
        headers["Cache-Control"] = f"public, max-age={cache_sec}"
    else:
        headers["Cache-Control"] = "no-store"
    return Response(json.dumps(payload), status=status, headers=headers)


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        path = urlparse(request.url).path

        if request.method == "OPTIONS" and path.startswith("/api/"):
            return _json_response({"ok": True})

        if path == "/api/gold" and request.method == "GET":
            return await self._handle_gold_spot()

        if path == "/api/analyze" and request.method == "POST":
            return await self._handle_ai_analyze(request)

        return await self.env.ASSETS.fetch(request)

    async def _handle_gold_spot(self) -> Response:
        try:
            resp = await fetch("https://api.gold-api.com/price/XAU")
            if not resp.ok:
                return _json_response({"error": "Upstream gold feed unavailable"}, status=502)
            text = await resp.text()
            data = json.loads(text)
            return _json_response(
                {
                    "symbol": "XAU/USD",
                    "price": data.get("price"),
                    "updatedAt": data.get("updatedAt"),
                    "source": "gold-api.com",
                },
                cache_sec=30,
            )
        except Exception as exc:
            return _json_response({"error": str(exc)}, status=500)

    async def _handle_ai_analyze(self, request) -> Response:
        try:
            raw = await request.text()
            body = json.loads(raw) if raw else {}
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        snapshot = body.get("snapshot", {})
        question = str(body.get("question", "Analyze the current GoldFlow X4 XAU/USD setup.")).strip()[:600]
        deep_mode = bool(body.get("deep", False))

        model = (
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
            if deep_mode
            else "@cf/meta/llama-3.1-8b-instruct-fp8-fast"
        )

        system_prompt = (
            "You are an institutional XAU/USD (Gold vs USD) ICT/SMC and Order-Flow analyst "
            "embedded inside the GoldFlow X4 terminal. "
            "Use ONLY the live telemetry provided in the snapshot—never invent prices. "
            "Format concisely in under 170 words using bold labels:\n"
            "**Bias:** (HTF alignment + dealing zone)\n"
            "**Flow & Liquidity:** (Delta %, CVD, recent BSL/SSL sweeps, OB/FVG)\n"
            "**Actionable Plan:** (Wait vs Long/Short condition, Entry/SL/TP reference if active)\n"
            "**Risk Note:** (Invalidation level; remind that proxy flow is estimated, not guaranteed)."
        )

        user_prompt = (
            f"Live GoldFlow X4 XAU/USD Telemetry:\n{json.dumps(snapshot, separators=(',', ':'))}\n\n"
            f"Trader Question: {question}"
        )

        ai_payload = _to_js_obj(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": 360 if deep_mode else 260,
                "temperature": 0.25,
                "stream": True,
            }
        )

        try:
            stream = await self.env.AI.run(model, ai_payload)
            return Response(
                stream,
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache",
                    "Access-Control-Allow-Origin": "*",
                    "X-AI-Model": model,
                },
            )
        except Exception as exc:
            return _json_response({"error": f"Workers AI error: {exc}"}, status=500)