import ast
import json


SCHEMA_TYPES = {
    "object": (dict,),
    "dict": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
    "float": (int, float),
}

PARSE_STRING_TYPES = {
    "object", "dict", "array",
    "integer", "number", "boolean", "float",
}


def _parse_string(value):
    try:
        return True, json.loads(value)
    except (ValueError, RecursionError):
        pass

    try:
        return True, ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return False, value


def _normalize_value(value, schema):
    """
    返回 (是否匹配, 转换后的值)。
    不修改传入对象。
    """
    if value is None and schema.get("nullable") is True:
        return True, value

    expected_type = schema.get("type")

    # 联合类型：按原顺序尝试。
    if isinstance(expected_type, list):
        for candidate_type in expected_type:
            matched, normalized = _normalize_value(
                value,
                {**schema, "type": candidate_type},
            )
            if matched:
                return True, normalized

        return False, value

    # 未声明类型时，根据已有字段推断。
    if expected_type is None:
        if "properties" in schema:
            return _normalize_value(
                value, {**schema, "type": "dict"}
            )

        if any(
            key in schema
            for key in ("items", "prefixItems", "minItems", "maxItems")
        ):
            return _normalize_value(
                value, {**schema, "type": "array"}
            )

        return True, value

    # 非字符串类型才尝试解析字符串。
    if (
        isinstance(value, str)
        and expected_type in PARSE_STRING_TYPES
    ):
        parsed, value = _parse_string(value)
        if not parsed:
            return False, value

        if value is None and schema.get("nullable") is True:
            return True, value

    if expected_type not in SCHEMA_TYPES:
        raise ValueError(
            f"Unsupported schema type: {expected_type!r}"
        )

    # 精确检查类型，避免把 bool 当成 integer。
    if type(value) not in SCHEMA_TYPES[expected_type]:
        return False, value

    # 对象：递归处理已定义的字段。
    if expected_type in ("object", "dict"):
        properties = schema.get("properties", {})
        normalized = {}

        for key, item in value.items():
            if key in properties:
                matched, item = _normalize_value(
                    item, properties[key]
                )
                if not matched:
                    return False, value

            normalized[key] = item

        return True, normalized

    # 数组：检查长度，并按位置或统一元素定义递归处理。
    if expected_type == "array":
        if len(value) < schema.get("minItems", 0):
            return False, value

        max_items = schema.get("maxItems")
        if max_items is not None and len(value) > max_items:
            return False, value

        prefix_items = schema.get("prefixItems", [])
        item_schema = schema.get("items")
        normalized = []

        for index, item in enumerate(value):
            # prefixItems 定义前几个位置；
            # items 定义其余位置。
            current_schema = (
                prefix_items[index]
                if index < len(prefix_items)
                else item_schema
            )

            # items: false 禁止超出 prefixItems 的元素。
            if current_schema is False:
                return False, value

            # 未提供约束或约束为 true 时，保留原值。
            if isinstance(current_schema, dict):
                matched, item = _normalize_value(
                    item, current_schema
                )
                if not matched:
                    return False, value

            normalized.append(item)

        return True, normalized

    return True, value


def _normalize_calls(tools, answer):
    """
    输入 tools、answer 的 JSON 字符串。
    成功返回调用列表，失败返回 None。
    """
    try:
        tools = json.loads(tools)
        calls = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(tools, list) or not isinstance(calls, list):
        return None

    tools_by_name = {tool["name"]: tool for tool in tools}
    normalized_calls = []

    for call in calls:
        if not isinstance(call, dict):
            return None

        if set(call) != {"name", "arguments"}:
            return None

        name = call["name"]
        arguments = call["arguments"]

        if not isinstance(name, str) or name not in tools_by_name:
            return None

        if not isinstance(arguments, dict):
            return None

        schema = tools_by_name[name]["parameters"]
        properties = schema.get("properties", {})

        # 拒绝工具定义以外的顶层参数名。
        if any(key not in properties for key in arguments):
            return None

        matched, arguments = _normalize_value(arguments, schema)
        if not matched:
            return None

        normalized_calls.append({
            "name": name,
            "arguments": arguments,
        })

    return normalized_calls


def normalize_answer(tools, answer):
    """
    成功则返回规范化后的 answer JSON 字符串。

    任意调用不匹配，或结果无法序列化时，
    整条 answer 保留原字符串，不做部分修复。
    """
    normalized_calls = _normalize_calls(tools, answer)
    if normalized_calls is None:
        return answer

    try:
        return json.dumps(normalized_calls, ensure_ascii=False)
    except (TypeError, ValueError):
        return answer



