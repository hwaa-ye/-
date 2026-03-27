import json
import sys


def _text(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}]}


def _tools() -> list[dict]:
    return [
        {
            "name": "weather_get",
            "description": "获取指定城市的天气信息，返回可读文本",
            "inputSchema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        {
            "name": "flight_log_analyze",
            "description": "分析飞行日志文本，返回可能原因与建议",
            "inputSchema": {
                "type": "object",
                "properties": {"log_text": {"type": "string"}},
                "required": ["log_text"],
            },
        },
        {
            "name": "no_fly_zone_check",
            "description": "基于地点描述给出禁飞/限飞风险提示（离线规则版）",
            "inputSchema": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    ]


def _weather_get(city: str) -> str:
    city = (city or "").strip() or "未知"
    return f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，南风1级，AQI21，最近6小时降雨概率极低"


def _flight_log_analyze(log_text: str) -> str:
    text = (log_text or "").lower()
    findings = []
    suggestions = []

    if any(k in text for k in ["low battery", "battery", "电量", "volt", "电压"]):
        findings.append("疑似电量不足/电压异常触发保护策略")
        suggestions.append("检查电池健康度与放电曲线，低温环境注意保温与预热")

    if any(k in text for k in ["gps", "定位", "卫星", "compass", "指南针"]):
        findings.append("疑似定位/罗盘异常导致姿态或返航决策异常")
        suggestions.append("远离强磁干扰源，重新校准罗盘，等待卫星数稳定后起飞")

    if any(k in text for k in ["wind", "大风", "gust", "风速"]):
        findings.append("疑似风速过大导致控制裕度不足")
        suggestions.append("降低飞行高度、缩短航线，必要时取消飞行或选择更稳态的时间窗口")

    if any(k in text for k in ["rth", "return to home", "failsafe", "返航"]):
        findings.append("日志包含返航触发信息（可能由低电量/信号丢失/用户触发引起）")
        suggestions.append("核对返航阈值设置与信号质量，确保返航高度高于障碍物")

    if not findings:
        findings.append("未识别到明确异常关键字，建议补充更完整的日志片段（含时间戳/告警码/传感器数据）")
        suggestions.append("优先检查电量、GPS、风速、指南针校准与飞控告警码")

    return "异常判断：\n- " + "\n- ".join(findings) + "\n\n建议：\n- " + "\n- ".join(suggestions)


def _no_fly_zone_check(location: str) -> str:
    loc = (location or "").strip()
    if not loc:
        return "未提供地点信息，无法判断禁飞/限飞风险。"
    risky_keywords = ["机场", "军", "军事", "政府", "高铁", "铁路枢纽", "电厂", "变电站", "油库"]
    if any(k in loc for k in risky_keywords):
        return f"地点“{loc}”存在较高禁飞/限飞风险（关键设施周边常见限制）。建议先查询当地空域/飞行管理要求并申请许可。"
    return f"地点“{loc}”未命中离线高风险规则，但仍建议飞前核对当地禁飞/限飞规定与现场警示标识。"


def _call_tool(name: str, arguments: dict) -> dict:
    if name == "weather_get":
        return _text(_weather_get(arguments.get("city", "")))
    if name == "flight_log_analyze":
        return _text(_flight_log_analyze(arguments.get("log_text", "")))
    if name == "no_fly_zone_check":
        return _text(_no_fly_zone_check(arguments.get("location", "")))
    return _text(f"未知工具：{name}")


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}

            if method == "initialize":
                result = {"server": {"name": "fei-da-drone-tools", "version": "0.1"}}
                resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
            elif method == "tools/list":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tools()}}
            elif method == "tools/call":
                name = params.get("name", "")
                arguments = params.get("arguments") or {}
                resp = {"jsonrpc": "2.0", "id": req_id, "result": _call_tool(name, arguments)}
            else:
                resp = {"jsonrpc": "2.0", "id": req_id, "result": _text(f"不支持的方法：{method}")}
        except Exception as e:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"message": str(e)}}

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

