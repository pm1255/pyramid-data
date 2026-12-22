"""Discrete facets of instructions, published measurements and verified evidence.

The three sources stay separate: an instruction may be annotated even if its
recording is quarantined. No generated text is turned into a physical event.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TAG_VERSION = "pyramid-tags-1.0"
UNKNOWN = "未知"
MEASURED = ("coordination", "motion", "gripper", "direction")
# Reuse the 3 cm / 10 degree cutoffs for substantial motion from semantic QC.
TRANSLATION_M = 0.03
ROTATION_DEG = 10.0
# motion._pose saves a movement primitive at 5 mm of net translation.
DIRECTION_MIN_M = 0.005

# Candidates are ordered by the first mention in the instruction. A phrase
# (e.g. "soap dish") takes precedence over overlapping individual words.
_SKILLS = {
    "拿取": (r"pick up|grab|take|retrieve", "拿起|拿取|取下"),
    "抓握": (r"grasp|grip|hold", "抓住|抓取|握住|夹住"),
    "取出": (
        r"take out|take(?= [^.,;!?]{1,80} out of\b)|remove from|extract",
        "取出|拿出|抽出",
    ),
    "放回": (r"put back|put(?= [^.,;!?]{1,60} back\b)|return", "放回|归位"),
    "放置": (r"place|put(?: down| in)?|set down", "放置|放入|放到|放下|放进|放在|置于"),
    "打开": (r"(?<!the )open|uncover", "开启|打开|掀开"),
    "关闭": (r"close|shut", "关闭|合上|关上"),
    "更换": (r"replace|swap", "更换|替换"),
    "推动": (r"push", "推开|推动|推回|推进|推入"),
    "拉动": (r"pull", "拉动|拉开|拉出|拉回"),
    "按压": (r"press|push down|tap", "按压|按下|点击"),
    "折叠": (r"fold", "折叠|叠起"),
    "卷起": (r"roll up|roll", "卷起|卷好"),
    "清理": (r"clear|clean", "清理|清洁|清扫"),
    "擦洗": (r"scrub|wipe|wash(?= the )", "擦洗|擦拭|刷洗"),
    "摆正": (r"stand up|arrange|adjust|align", "调整|摆正|整理|对齐"),
    "移送": (r"move|transport|carry", "移送|移动|搬运"),
    "交接": (r"hand over|pass|transfer", "交接|递给|传递"),
    "抬起": (r"raise|lift", "升起|抬起|提起"),
    "插入": (r"insert|plug in", "插入|插上"),
    "旋转": (r"twist|rotate|turn", "旋转|转动"),
    "盛取": (r"scoop", "盛取|舀起"),
    "倾倒": (r"pour", "倒入|倾倒"),
    "覆盖": (r"cover", "覆盖|盖上"),
    "收纳": (r"pack|store", "收好|装入"),
    "切割": (r"cut|slice(?= the )|chop", "切割|切片|切开"),
    "操作设备": (r"use", "使用|操作"),
}
_OBJECTS = {
    "餐盒": (r"(?:disposable )?food container|lunch ?box", "餐盒|保鲜盒|饭盒"),
    "纸巾盒": (r"tissue box", "纸巾盒"),
    "计算器": (r"calculator", "计算器"),
    "台灯": (r"(?:desk )?lamp", "台灯"),
    "桌布": (r"tablecloth", "桌布"),
    "蒸盘": (r"steamer tray", "蒸盘|蒸屉"),
    "锅": (r"(?:inner )?pot", "内锅|锅具|内胆"),
    "肥皂盒": (r"soap dish", "皂盒|肥皂盒"),
    "锅盖": (r"rice cooker lid|pot lid", "锅盖"),
    "柜中物品": (r"storage cabinet items", "柜中物品"),
    "杂物": (r"misc(?:ellaneous)? items", "杂物"),
    "笔": (r"pens?|pencils?", "钢笔|铅笔|圆珠笔"),
    "笔袋": (r"stationery pouch|pencil case", "笔袋"),
    "衣物": (r"shirts?|trousers|clothes|pants|t-shirts?", "衣服|衣物|衬衫|裤子"),
    "相框": (r"photo frame|picture frame", "相框"),
    "抽屉": (r"(?:detergent )?drawer", "抽屉"),
    "创可贴": (r"band[ -]?aid|bandage", "创可贴"),
    "收纳盒": (r"storage box", "收纳盒"),
    "化妆工具": (r"makeup tools?", "化妆工具"),
    "马桶": (r"toilet", "马桶"),
    "马桶刷": (r"toilet brush", "马桶刷"),
    "沐浴露": (r"body wash", "沐浴露"),
    "毛巾": (r"towels?", "毛巾"),
    "喷瓶": (r"spray bottle", "喷瓶|喷雾瓶"),
    "文件夹": (r"folder", "文件夹"),
    "棉球": (r"cotton balls?", "棉球"),
    "托盘": (r"(?:refrigerator )?tray", "托盘"),
    "柜门": (r"(?:storage )?cabinet doors?", "柜门"),
    "柜子": (r"(?:storage )?cabinet", "柜子|储物柜"),
    "牙刷": (r"toothbrush", "牙刷"),
    "杯子": (r"(?:coffee )?(?:cups?|mugs?)", "杯子|水杯|咖啡杯"),
    "风扇": (r"(?:desk )?fan", "风扇"),
    "长尾夹": (r"binder clip", "长尾夹"),
    "方块": (r"cubes?|blocks?", "方块|积木"),
    "夹爪": (r"gripper", "夹爪"),
    "按钮": (r"button", "按钮"),
    "电饭锅": (r"rice cooker", "电饭锅|电饭煲"),
    "勺子": (r"(?:wooden )?spoon", "勺子|饭勺"),
    "米饭": (r"rice", "米饭"),
    "蔬菜": (r"(?:leafy )?greens|vegetables?|carrots?", "蔬菜|青菜|胡萝卜"),
    "面包": (r"bread", "面包"),
    "行李箱": (r"suitcase", "行李箱"),
    "护肤品": (r"skin care products", "护肤品"),
    "手机壳": (r"phone case", "手机壳"),
    "微波炉": (r"microwave", "微波炉"),
    "冰箱": (r"fridge|refrigerator", "冰箱"),
    "瓶子": (r"bottles?", "瓶子|水瓶"),
    "碗": (r"bowls?", "碗"),
    "门": (r"doors?", "房门"),
    "把手": (r"handle", "把手"),
    "钥匙": (r"keys?", "钥匙"),
    "收纳篮": (r"basket", "收纳篮"),
    "置物架": (r"shelf", "置物架"),
}
_SCENES = {
    "厨房": (r"kitchen", "厨房"),
    "客厅": (r"living room", "客厅"),
    "卫生间": (r"bathroom|restroom", "卫生间|洗手间|浴室"),
    "卧室": (r"bedroom", "卧室"),
    "办公室": (r"office", "办公室"),
    "阳台": (r"balcony", "阳台"),
    "车间": (r"workshop|factory", "车间|工厂"),
    "住宅": (r"home(?! office)", "住宅|家中|家里"),
}
# Environmental cues do not establish a room. A desk may be in a bedroom.
_CONTEXTS = {
    "桌面": (
        r"(?:coffee )?table|(?:computer )?desk(?! (?:lamp|fan))",
        "桌上|桌面|台面",
    ),
    "烹饪设备": (
        r"microwave|rice cooker|induction cooker|steamer",
        "微波炉|电饭锅|电饭煲|电磁炉",
    ),
    "冰箱": (r"fridge|refrigerator", "冰箱"),
    "柜屉": (r"drawer|cabinet|cubby|dresser", "抽屉|柜子|储物柜|柜门"),
    "搁架": (r"shelf|rack", "置物架|架子"),
    "储物容器": (
        r"storage box|basket|pouch|suitcase|bread box",
        "收纳盒|收纳篮|笔袋|行李箱",
    ),
    "卫浴设施": (r"bathtub|toilet|shower|washbasin", "浴缸|马桶|淋浴|洗手池"),
}


def _compile(rules):
    return [
        (label, re.compile(r"(?a:\b(?:" + en + r")\b)|" + zh, re.I))
        for label, (en, zh) in rules.items()
    ]


_FIELDS = {"skill": _SKILLS, "object": _OBJECTS, "scene": _SCENES, "context": _CONTEXTS}
_COMPILED = {k: _compile(rules) for k, rules in _FIELDS.items()}
_NEGATED = re.compile(
    r"(?:\b(?:not|don['’]t|never|avoid)\s+|不要|不准|禁止|勿|别)\s*$", re.I
)


def _matches(text, rules, ignore_negations=False):
    hits = [
        (m.start(), -len(m.group()), label)
        for label, pattern in rules
        for m in pattern.finditer(text)
        if not ignore_negations or not _NEGATED.search(text[: m.start()])
    ]
    end = 0
    result = []
    seen = set()
    for start, negative_size, label in sorted(hits):
        if start < end:
            continue
        end = start - negative_size
        if label not in seen:
            seen.add(label)
            result.append(dict(label=label, start=start, end=end, text=text[start:end]))
    return result


_GRIP = {
    "open": "张开",
    "close": "闭合",
    "stable": "稳定",
    "increase": "读数增加",
    "decrease": "读数减小",
}
_PRIMITIVES = {
    "move",
    "rotate",
    "joint_move",
    "idle",
    "move_return",
    "rotate_return",
    "joint_return",
    "gripper_increase",
    "gripper_decrease",
    "gripper_open",
    "gripper_close",
    "gripper_return",
}


def _number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _hand(hand, frame):
    tag = dict(
        valid=False, motion=UNKNOWN, direction=UNKNOWN, gripper=UNKNOWN, active=None
    )
    if not isinstance(hand, dict) or hand.get("valid") is not True:
        return tag
    primitives = set(hand.get("primitives") or [])
    if not primitives or not primitives.issubset(_PRIMITIVES):
        return tag
    grip = _GRIP.get((hand.get("gripper") or {}).get("change"), UNKNOWN)
    if "gripper_return" in primitives:
        grip = "变化后回位"
    moving = bool(primitives & {"move", "move_return"})
    rotating = bool(primitives & {"rotate", "rotate_return"})
    joint = bool(primitives & {"joint_move", "joint_return"})
    if moving and rotating:
        motion = "平移与转动"
    elif moving:
        motion = "往返平移" if "move_return" in primitives else "平移"
    elif rotating:
        motion = "往返转动" if "rotate_return" in primitives else "转动"
    elif joint:
        motion = "关节运动"
    elif "idle" in primitives:
        motion = "基本静止"
    else:
        motion = "仅夹爪"

    delta = hand.get("delta_xyz_m")
    angle = hand.get("rotation_deg")
    if angle is not None and not _number(angle):
        return tag
    direction = UNKNOWN
    distance = None
    if delta is not None:
        if (
            not isinstance(delta, (list, tuple))
            or len(delta) != 3
            or not all(map(_number, delta))
        ):
            return tag
        distance = math.hypot(*delta)
        if not math.isfinite(distance):
            return tag
        if frame == "episode_right_anchor":
            axis = max(range(3), key=lambda i: abs(delta[i]))
            direction = ("+" if delta[axis] > 0 else "-") + "XYZ"[axis]
            if distance < DIRECTION_MIN_M:
                direction = "无显著净移"
    active = None
    if grip not in {UNKNOWN, "稳定"} or joint:
        active = True
    elif distance is not None and _number(angle):
        active = distance >= TRANSLATION_M or abs(angle) >= ROTATION_DEG
    elif primitives == {"idle"}:
        active = False
    tag.update(
        valid=True, motion=motion, direction=direction, gripper=grip, active=active
    )
    tag["net_m"] = distance
    return tag


def _grip_tag(values):
    observed = set(values) - {UNKNOWN}
    if {"张开", "闭合"} <= observed:
        return "有开有合"
    if {"读数增加", "读数减小"} <= observed:
        return "读数双向变化"
    for value in (
        "有开有合",
        "张开",
        "闭合",
        "读数双向变化",
        "读数增加",
        "读数减小",
        "变化后回位",
        "稳定",
    ):
        if value in observed:
            return value
    return UNKNOWN


def window_tags(window):
    """Return a discrete reading of one published motion window, including each side."""
    m = window.get("measurement") or {}
    frame = m.get("reference_frame", "none")
    publish = window.get("publish_measurement", True) is True and m.get("valid") is True
    hands = (m.get("hands") or {}) if publish else {}
    by_side = {
        side: _hand(hands.get(side), frame) for side in ("left", "right", "single")
    }
    result = dict(version=TAG_VERSION, reference_frame=frame, **by_side)
    sides = [side for side in by_side if by_side[side]["valid"]]
    active = [by_side[side]["active"] for side in sides]
    coordination = UNKNOWN
    if sides == ["left", "right"] and None not in active:
        coordination = {
            (True, True): "双侧活动",
            (True, False): "左侧为主",
            (False, True): "右侧为主",
            (False, False): "双侧低活动",
        }[tuple(active)]
    elif sides == ["single"] and None not in active:
        coordination = "单臂活动" if active[0] else "单臂低活动"
    motions = {by_side[side]["motion"] for side in sides} - {"基本静止"}
    if not motions:
        motion = "基本静止" if sides else UNKNOWN
    elif len(motions) == 1:
        motion = next(iter(motions))
    else:
        motion = "双侧不同运动"
    # Use the larger net displacement. Never add vectors of different hands.
    dominant = (
        max(sides, key=lambda side: by_side[side]["net_m"] or 0) if sides else None
    )
    result.update(
        coordination=coordination,
        motion=motion,
        gripper=_grip_tag(by_side[side]["gripper"] for side in sides),
        direction=by_side[dominant]["direction"] if dominant else UNKNOWN,
        direction_hand=dominant
        if dominant and by_side[dominant]["direction"] not in {UNKNOWN, "无显著净移"}
        else None,
    )
    return result


def _verified(subtasks, motions):
    """Keep original frame spans and reject orphaned and unpublished descriptions."""
    parents = {}
    records = []
    for t in subtasks:
        if t.get("publish") is True and t.get("status") == "verified":
            parents[t["id"]] = t
            text = " · ".join(str(v) for v in (t.get("goal"), t.get("object")) if v)
            records.append(
                dict(
                    id=t["id"],
                    start=t["start"],
                    end=t["end"],
                    type="子任务",
                    value=text,
                    evidence_frames=t.get("evidence_frames", []),
                )
            )
    for m in motions:
        s = m.get("semantic", {})
        p = parents.get(m.get("subtask_id"))
        if not p or s.get("status") != "verified" or m.get("publish_semantic") is False:
            continue
        if not p["start"] <= m["start"] <= m["end"] <= p["end"]:
            continue
        desc = s.get("description", {})
        text = " · ".join(
            f"{label}{desc[k]}"
            for k, label in (("left", "左手"), ("right", "右手"))
            if desc.get(k)
        )
        records.append(
            dict(
                id=m["id"],
                start=m["start"],
                end=m["end"],
                type="Motion CoT",
                value=text,
                evidence_frames=s.get("evidence_frames", []),
            )
        )
    return records


def classify(row, windows, subtasks, motions):
    """Build one episode's independent instruction, motion and verification facets."""
    text = row.get("task") or ""
    result = dict(version=TAG_VERSION, evidence={}, matches={})
    for field, rules in _COMPILED.items():
        matches = _matches(text, rules, ignore_negations=field == "skill")
        labels = [m["label"] for m in matches]
        result["matches"][field] = matches
        result[field + "s"] = labels
        result[field] = labels[0] if labels else UNKNOWN
        result["evidence"][field] = "指令候选" if labels else UNKNOWN

    windows, subtasks, motions = map(list, (windows, subtasks, motions))
    for records in (windows, subtasks, motions):
        for x in records:
            if x.get("episode_id", row.get("id")) != row.get("id"):
                raise ValueError("标签证据与片段编号不一致")
            if (
                row.get("source_id")
                and x.get("source_id", row["source_id"]) != row["source_id"]
            ):
                raise ValueError("标签证据与片段来源不一致")
    if row.get("status", "pass") != "pass" or row.get("published") is False:
        windows, subtasks, motions = [], [], []
    result["verified"] = _verified(subtasks, motions)
    counts = {k: Counter() for k in MEASURED}
    for w in windows:
        tags = window_tags(w)
        for k in counts:
            counts[k][tags[k]] += 1
    result["counts"] = {k: dict(v) for k, v in counts.items()}
    for k, frequencies in counts.items():
        known = frequencies.copy()
        known.pop(UNKNOWN, None)
        if k == "gripper":
            result[k] = _grip_tag(known)
        else:
            result[k] = known.most_common(1)[0][0] if known else UNKNOWN
        result["evidence"][k] = "轨迹测量" if known else UNKNOWN
    return result
