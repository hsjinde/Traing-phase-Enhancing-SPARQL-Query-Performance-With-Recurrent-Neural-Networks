"""
Utilities for deriving training labels from SPARQL query triples.

標籤規則依論文：每組三元組先轉成 A/a/B/b/C/c/D 七種型態，
排序後依位置給第 1/2/3 組字母（例如 AfJ、bfj、AEI）。
LC-QuAD 會產生 14 種子標籤、21 種標籤組合，對應查詢端的 14 個 BR 模型
與 EndtoEnd.py 的模板清單（見 to_template_code）。

Example:
    import pandas as pd
    from AutotagTarget import GetTarget

    train_data = pd.read_excel("Data/LCQUAD.xlsx")
    processed_data = GetTarget(train_data)
"""

import re
import warnings


LABEL_TRANSITIONS = {
    "S P ?ans ": "A",
    "S P ?x ": "a",
    "?ans P O ": "B",
    "?x P O ": "b",
    "?ans P ?x ": "C",
    "?x P ?ans ": "c",
    "S P O ": "D",
}

# Backwards-compatible name used by the original script.
Labletrans = LABEL_TRANSITIONS

# 論文（Fig. 6、Fig. 8；碩論表 3.1-6 ~ 3.1-8）的子標籤編碼：
# 先把同一題的三元組型態依 A, a, B, b, C, c 排序，
# 排在第 1 個的用第 1 組字母 (A a B b C c)，
# 第 2 個用第 2 組 (E e F f G g)，第 3 個用第 3 組 (H h I i J j)。
# 例如 (?ans,P,?x)(?x,P,O)(S,P,?ans) -> C, b, A -> 排序 A, b, C -> AfJ。
TRIPLE_ORDER = "AaBbCcD"

POSITIONAL_LETTERS = {
    "A": ["A", "E", "H"],
    "a": ["a", "e", "h"],
    "B": ["B", "F", "I"],
    "b": ["b", "f", "i"],
    "C": ["C", "G", "J"],
    "c": ["c", "g", "j"],
    # ASK 查詢 (S, P, O) 只有一種標籤，不論位置都標成 D。
    "D": ["D", "D", "D"],
}

# 舊名稱保留給外部程式使用。
LABEL_SEQUENCE = POSITIONAL_LETTERS

MAX_TRIPLES = len(POSITIONAL_LETTERS["A"])


def GetTarget(train_data):
    if "query" not in train_data.columns:
        raise KeyError("GetTarget expects a dataframe with a 'query' column.")

    train_data = train_data.copy()
    if "lable" not in train_data.columns:
        insert_at = min(2, len(train_data.columns))
        train_data.insert(insert_at, "lable", None)

    for index, sparql in train_data["query"].items():
        query_body = _extract_query_body(str(sparql))
        spo_pattern = GetSPO(query_body)
        normalized_pattern = Convert_question_mark(spo_pattern, train_data, index)
        raw_labels = get_target(normalized_pattern)
        train_data.at[index, "lable"] = get_lable(raw_labels)

    return train_data


def _extract_query_body(query):
    match = re.search(r"\{(.*)\}", query, re.S)
    return match.group(1) if match else query


def GetSPO(subquery):
    pattern = []
    variable_count = 0

    for token in subquery.split():
        # 三元組之間的 "." 有時黏在下一個詞前面（例如 ".?uri"），兩端都要去掉，
        # 否則 ".?uri" 會被當成另一個變數。
        token = token.strip(".;")
        if not token:
            continue

        if "?" in token:
            pattern.append(token)
        else:
            pattern.append(("S", "P", "O")[variable_count % 3])
        variable_count += 1

    return pattern


def Delrdftype(query):
    query = list(query)
    while "rdf:type" in query:
        type_index = query.index("rdf:type")
        del query[max(type_index - 1, 0) : type_index + 2]
    return query


def Getans(query):
    """回傳 SELECT 子句中的答案變數，例如 ``?uri``。

    支援 ``SELECT DISTINCT ?uri``、``SELECT DISTINCT COUNT(?uri)``、
    ``SELECT (COUNT(DISTINCT ?uri) AS ?c)`` 等寫法；ASK 查詢或找不到時回傳 None。
    """
    select_match = re.search(r"\bSELECT\b(.*?)(?:\bWHERE\b|\{)", query, re.I | re.S)
    if not select_match:
        return None

    variable = re.search(r"\?\w+", select_match.group(1))
    return variable.group(0) if variable else None


def Convert_question_mark(query, train_data, index):
    variables = []
    for token in query:
        if "?" in token and token not in variables:
            variables.append(token)

    if not variables:
        return list(query)

    ans = variables[0]
    if len(variables) > 1:
        detected_ans = Getans(str(train_data.at[index, "query"]))
        if detected_ans in variables:
            ans = detected_ans

    normalized = []
    for token in query:
        if "?" in token:
            normalized.append("?ans" if token == ans else "?x")
        else:
            normalized.append(token)
    return normalized


def get_target(*args, strict=True):
    if len(args) == 3:
        train_data, query, index = args
    elif len(args) == 1:
        train_data, query, index = None, args[0], None
    else:
        raise TypeError("get_target expects query or train_data, query, index.")

    labels = []
    for i in range(0, len(query) - 2, 3):
        pattern = f"{query[i]} {query[i + 1]} {query[i + 2]} "
        label = LABEL_TRANSITIONS.get(pattern)
        if label is None:
            message = f"無法辨識的三元組型態: {pattern.strip()!r}"
            if strict:
                raise ValueError(message)
            warnings.warn(message)
            continue
        labels.append(label)

    if train_data is not None:
        train_data.at[index, "lable"] = labels

    return labels


def get_lable(lable):
    """把三元組型態清單轉成論文的位置式子標籤。

    >>> get_lable(["C", "b", "A"])
    ['A', 'f', 'J']
    >>> get_lable(["A", "A", "B"])
    ['A', 'E', 'I']
    """
    if not lable:
        return ["d"]

    unknown = [label for label in lable if label not in POSITIONAL_LETTERS]
    if unknown:
        raise ValueError(f"未知的三元組型態: {unknown}")

    ordered = sorted(lable, key=TRIPLE_ORDER.index)
    if len(ordered) > MAX_TRIPLES:
        warnings.warn(
            f"論文的標籤編碼最多 {MAX_TRIPLES} 組三元組，"
            f"{''.join(ordered)} 只保留排序後的前 {MAX_TRIPLES} 組。"
        )
        ordered = ordered[:MAX_TRIPLES]

    return [POSITIONAL_LETTERS[label][position] for position, label in enumerate(ordered)]


_BASE_TYPE = {letter: base for base, letters in POSITIONAL_LETTERS.items() for letter in letters}


def to_template_code(lable):
    """把位置式子標籤轉回查詢端使用的模板代碼。

    查詢 repo 的 ``dictionary``（EndtoEnd.py / QA_withDBpedia.py）用的是型態字母，
    例如 ``['A', 'f', 'J'] -> 'AbC'``、``['B', 'F', 'I'] -> 'BBB'``。
    """
    if lable == ["d"]:
        return ""
    return "".join(_BASE_TYPE[label] for label in lable)
