"""
normalize tools of xlam datasets to fit the scheme of BFCL
"""

import ast
import copy
import json
import re


TYPE_MAPPING = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "float",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "dict",
    "object": "dict",
}


def clean_type_suffixes(schema):
    """
    There are some samples have the following `type`:
        "str, optional, default=100"
    To handle it, we just remove `default` and `optional`
    So "str, optional, default=100" -> "str"
    """
    type_text = schema.get("type").strip()
    type_text = re.sub(
        r",\s*default\s*(?:=\s*)?(.+?)\s*$",
        "",
        type_text,
        flags=re.I,
    )
    type_text = re.sub(
        r",\s*optional\s*$",
        "",
        type_text,
        flags=re.I,
    ).strip()
    schema["type"] = type_text.strip()
    
def parse_type_schema(type_text):
    def parse_node(node):
        if isinstance(node, ast.Name):
            name = node.id.lower()
            if name in ("set", "tuple"):
                return {"type": "array"}
            if name in TYPE_MAPPING:
                return {"type": TYPE_MAPPING[name]}
            raise ValueError(f"Unsupported type: {node.id}")
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            # List[xxx]
            name = node.value.id.lower()
            if name == "list":
                return {
                    "type": "array",
                    "items": parse_node(node.slice),
                }
            
            args = (
                list(node.slice.elts)
                if isinstance(node.slice, ast.Tuple)
                else [node.slice]
            )

            if name == "union":
                if (
                    len(args) == 2
                    and all(isinstance(arg, ast.Name) for arg in args)
                    and {arg.id.lower() for arg in args} == {"int", "float"}
                ):
                    return {"type": "number"}
            if name == "tuple":
                items = [parse_node(arg) for arg in args]
                schema = {
                    "type": "array",
                    "prefixItems": items,
                    "minItems": len(items),
                    "maxItems": len(items),
                }
                return schema

        raise ValueError(
            f"Unsupported type: {ast.unparse(node)}"
        )

    node = ast.parse(type_text.strip(), mode="eval").body
    return parse_node(node)

def normalize_schema(parameter: dict):
    """
    paramter: dict, e.g. {
        "description": "The type of giveaways to retrieve (e.g., game, loot, beta).",
        "type": "str", / "type": "Callable[int]" / "type": "List[List[Union[int, float]]]"
        "default": "game"
    }
    """
    schema = copy.deepcopy(parameter)

    clean_type_suffixes(schema)
    type_text = schema["type"]
    type_name = type_text.lower()
    if type_name not in ("str", "string") and schema.get("default") == "":
        schema.pop("default")

    if type_name in TYPE_MAPPING:
        schema["type"] = TYPE_MAPPING[type_name]
    elif "callable" in type_name:
        # handle "type": "Callable[xxx]"
        schema.pop("type")
        schema["description"] = (
            f"{schema.get("description", "")}\npython type: {type_text}"
        ).strip()
    else:
        # List[int], Tuple, set, Union etc..
        schema.update(parse_type_schema(type_text))
    return schema

