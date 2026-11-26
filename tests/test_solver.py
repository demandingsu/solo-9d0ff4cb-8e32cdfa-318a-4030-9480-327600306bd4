"""求解器核心逻辑测试。"""

from __future__ import annotations

import itertools

import pytest

from app.solver import Solver
from tests.factories import cell, link, node, panel, request


def _top_panel(pid: str, price: float = 100.0, point: bool = False):
    """上排板：上中（入口侧）+ 下中（接缝侧），可带板内展点。"""
    nodes = [
        node("top", 0.5, 0.0, connector=True),
        node("mid", 0.5, 0.5),
        node("bot", 0.5, 1.0, connector=True),
    ]
    links_ = [link("top", "mid"), link("mid", "bot")]
    return panel(pid, price, nodes, links_, point_ids=["mid"] if point else [])


def _bottom_panel(pid: str, price: float = 100.0, connected: bool = True):
    """底排板：仅上中接头 + 板内展点；connected=False 时展点不接线。"""
    nodes = [
        node("top", 0.5, 0.0, connector=True),
        node("p", 0.5, 0.5),
    ]
    links_ = [link("top", "p")] if connected else []
    return panel(pid, price, nodes, links_, point_ids=["p"])


def _elbow_panel(pid: str, price: float = 100.0):
    """弯板：上中 -> 右中。"""
    return panel(
        pid,
        price,
        [
            node("top", 0.5, 0.0, connector=True),
            node("right", 1.0, 0.5, connector=True),
        ],
        [link("top", "right")],
    )


class TestFeasible:
    def test_two_stacked_panels_reach_point(self) -> None:
        panels = {
            "A": _top_panel("A", 100),
            "B": _bottom_panel("B", 80),
        }
        req = request(
            2,
            1,
            panels,
            [cell(0, 0, True, ["A"]), cell(1, 0, False, old_panel="B")],
            entrance=(0.5, 0),
            must_reach=[(0.5, 1.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["choices"] == ["A", "B"]
        # 第二格留用旧板，只算备板钱。
        assert result["total_cost"] == 100.0

    def test_cheapest_candidate_wins(self) -> None:
        def single(pid: str, price: float):
            return panel(
                pid,
                price,
                [node("top", 0.5, 0.0, connector=True), node("p", 0.5, 0.5)],
                [link("top", "p")],
                point_ids=["p"],
            )

        panels = {"CHEAP": single("CHEAP", 50), "PRICEY": single("PRICEY", 150)}
        req = request(
            1,
            1,
            panels,
            [cell(0, 0, True, ["PRICEY", "CHEAP"])],
            entrance=(0.5, 0),
            must_reach=[(0.5, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["choices"] == ["CHEAP"]
        assert result["total_cost"] == 50.0

    def test_all_old_panels_cost_zero(self) -> None:
        panels = {
            "A": _top_panel("A", 100),
            "B": _bottom_panel("B", 100),
        }
        req = request(
            2,
            1,
            panels,
            [
                cell(0, 0, False, old_panel="A"),
                cell(1, 0, False, old_panel="B"),
            ],
            entrance=(0.5, 0),
            must_reach=[(0.5, 1.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["total_cost"] == 0.0

    def test_elbow_chain_on_two_by_two(self) -> None:
        # 入口(0.5,0)：(0,0) 弯板接上缘与右接缝；(0,1) 横向到下接缝；
        # (1,1) 顶接头接板内展点；(1,0) 无接头板（内部格不能朝外缘伸接头）。
        h_panel = panel(
            "H",
            70,
            [
                node("l", 0.0, 0.5, connector=True),
                node("b", 0.5, 1.0, connector=True),
            ],
            [link("l", "b")],
        )
        bottom_right = panel(
            "E2",
            90,
            [
                node("top", 0.5, 0.0, connector=True),
                node("p", 0.5, 0.5),
            ],
            [link("top", "p")],
            point_ids=["p"],
        )
        blank = panel("DUMMY", 10, [node("p", 0.5, 0.5)], point_ids=["p"])
        panels = {
            "E1": _elbow_panel("E1", 90),
            "H": h_panel,
            "E2": bottom_right,
            "DUMMY": blank,
        }
        req = request(
            2,
            2,
            panels,
            [
                cell(0, 0, True, ["E1"]),
                cell(0, 1, True, ["H"]),
                cell(1, 0, True, ["DUMMY"]),
                cell(1, 1, True, ["E2"]),
            ],
            entrance=(0.5, 0),
            must_reach=[(1.5, 1.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["total_cost"] == 90 + 70 + 10 + 90


class TestInfeasible:
    def test_seam_mismatch_reported(self) -> None:
        panels = {
            "A": panel(
                "A",
                100,
                [
                    node("top", 0.5, 0.0, connector=True),
                    node("right", 1.0, 0.5, connector=True),
                ],
                [link("top", "right")],
            ),
            "B": panel(
                "B",
                80,
                [node("p", 0.5, 0.5)],
                point_ids=["p"],
            ),
        }
        req = request(
            1,
            2,
            panels,
            [cell(0, 0, True, ["A"]), cell(0, 1, True, ["B"])],
            entrance=(0.5, 0),
            must_reach=[(1.5, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "接缝" in result["reason"]

    def test_unreachable_point_reported(self) -> None:
        panels = {
            "A": _top_panel("A", 100),
            "B": _bottom_panel("B", 60, connected=False),
        }
        req = request(
            2,
            1,
            panels,
            [cell(0, 0, True, ["A"]), cell(1, 0, True, ["B"])],
            entrance=(0.5, 0),
            must_reach=[(0.5, 1.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "无法从入口" in result["reason"]

    def test_outer_edge_connector_forbidden(self) -> None:
        panels = {
            "A": panel(
                "A",
                100,
                [
                    node("top", 0.5, 0.0, connector=True),
                    node("leak", 0.0, 0.5, connector=True),
                ],
                [link("top", "leak")],
            ),
        }
        req = request(
            1,
            1,
            panels,
            [cell(0, 0, True, ["A"])],
            entrance=(0.5, 0),
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "外缘" in result["reason"]

    def test_corner_connector_rejected(self) -> None:
        panels = {
            "A": panel(
                "A",
                100,
                [
                    node("top", 0.5, 0.0, connector=True),
                    node("corner", 1.0, 1.0, connector=True),
                ],
                [link("top", "corner")],
            ),
        }
        req = request(
            1,
            1,
            panels,
            [cell(0, 0, True, ["A"])],
            entrance=(0.5, 0),
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "角" in result["reason"]

    def test_missing_point_on_panel_reported(self) -> None:
        panels = {
            "A": panel(
                "A",
                100,
                [
                    node("top", 0.5, 0.0, connector=True),
                    node("bot", 0.5, 1.0, connector=True),
                ],
                [link("top", "bot")],
            ),
        }
        req = request(
            1,
            1,
            panels,
            [cell(0, 0, True, ["A"])],
            entrance=(0.5, 0),
            must_reach=[(0.3, 0.3)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "必达展点" in result["reason"]


class TestExhaustive:
    def test_brute_force_matches_solver_on_tall_grid(self) -> None:
        """3 行单列、每格两候选 + 旧板：求解器结果与朴素枚举一致。"""
        panel_ids = [f"P{i}" for i in range(4)]
        panels = {}
        for i, pid in enumerate(panel_ids):
            price = 10 + i * 7
            panels[f"{pid}-T"] = _top_panel(f"{pid}-T", price)
            panels[f"{pid}-B"] = _bottom_panel(f"{pid}-B", price)

        cells = []
        for r in range(3):
            suffix = "-B" if r == 2 else "-T"
            opts = [f"{panel_ids[0]}{suffix}", f"{panel_ids[1]}{suffix}"]
            if r % 2 == 0:
                cells.append(cell(r, 0, True, opts))
            else:
                cells.append(
                    cell(r, 0, False, opts, old_panel=f"{panel_ids[3]}{suffix}")
                )
        req = request(
            3,
            1,
            panels,
            cells,
            entrance=(0.5, 0),
            must_reach=[(0.5, 2.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True

        # 朴素枚举全部 3x2x3=18 种组合，独立验证最低价。
        options_per_cell = []
        for r in range(3):
            suffix = "-B" if r == 2 else "-T"
            paid = [
                (f"{panel_ids[0]}{suffix}", panels[f"{panel_ids[0]}{suffix}"].price),
                (f"{panel_ids[1]}{suffix}", panels[f"{panel_ids[1]}{suffix}"].price),
            ]
            if r % 2 == 0:
                options_per_cell.append(paid)
            else:
                options_per_cell.append(
                    paid + [(f"{panel_ids[3]}{suffix}", 0.0)]
                )
        brute_min = min(
            sum(price for _, price in combo)
            for combo in itertools.product(*options_per_cell)
        )
        assert result["total_cost"] == pytest.approx(brute_min)
        # 两个必换格各取最便宜的 10 元板 = 20，中间留旧 = 0。
        assert result["total_cost"] == 20.0

    def test_max_grid_3x4_runs_and_explores_all(self) -> None:
        """3x4 满格（每格都给合法板）确保规模上限下求解器可完成。"""
        # 只让入口所在列走竖线，其余格放无接头板，避免外缘/接缝冲突。
        blank = panel(
            "BLANK",
            5,
            [node("p", 0.5, 0.5)],
            point_ids=["p"],
        )
        panels = {
            "BLANK": blank,
            "T0": _top_panel("T0", 11),
            "T1": _top_panel("T1", 17),
            "M0": _top_panel("M0", 12),
            "M1": _top_panel("M1", 18),
            "B0": _bottom_panel("B0", 13),
            "B1": _bottom_panel("B1", 19),
        }
        cells = []
        for r in range(3):
            for c in range(4):
                if c == 0:
                    if r == 0:
                        cells.append(cell(r, c, True, ["T0", "T1"]))
                    elif r == 1:
                        cells.append(cell(r, c, True, ["M0", "M1"]))
                    else:
                        cells.append(cell(r, c, True, ["B0", "B1"]))
                else:
                    cells.append(cell(r, c, False, ["BLANK"], old_panel="BLANK"))
        req = request(
            3,
            4,
            panels,
            cells,
            entrance=(0.5, 0),
            must_reach=[(0.5, 2.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["total_cost"] == 11 + 12 + 13
        # 每格 2~3 种选择，完整评估数应在预期量级（2*2*2*3^9=112k 上限内）。
        assert result["stats"]["complete_combinations_evaluated"] >= 1


class TestEntrance:
    def test_entrance_without_connector_fails(self) -> None:
        panels = {
            "A": panel(
                "A",
                100,
                [node("p", 0.5, 0.5)],
                point_ids=["p"],
            ),
        }
        req = request(
            1,
            1,
            panels,
            [cell(0, 0, True, ["A"])],
            entrance=(0.5, 0),
            must_reach=[(0.5, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "入口" in result["reason"]

    def test_side_entrance_works(self) -> None:
        # 左缘入口，左格横向到右接缝；右格只留左接头（右缘不得有接头）。
        left = panel(
            "L",
            100,
            [
                node("l", 0.0, 0.5, connector=True),
                node("p", 0.5, 0.5),
                node("r", 1.0, 0.5, connector=True),
            ],
            [link("l", "p"), link("p", "r")],
            point_ids=["p"],
        )
        right = panel(
            "R",
            50,
            [node("l", 0.0, 0.5, connector=True)],
        )
        req = request(
            1,
            2,
            {"L": left, "R": right},
            [cell(0, 0, True, ["L"]), cell(0, 1, True, ["R"])],
            entrance=(0, 0.5),
            must_reach=[(0.5, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["total_cost"] == 150.0


def _seam_left_panel(pid: str = "L", price: float = 100.0):
    """左格板：上入口 -> 右接缝，展点标记只打在接缝端 (1,0.5)。"""
    return panel(
        pid,
        price,
        [
            node("top", 0.5, 0.0, connector=True),
            node("right", 1.0, 0.5, connector=True),
            node("sp", 1.0, 0.5),
        ],
        [link("top", "right"), link("right", "sp")],
        point_ids=["sp"],
    )


class TestSeamSideMarker:
    """展点坐标落在接缝上、标记只出现在接缝一侧。"""

    def test_marker_on_one_side_counts(self) -> None:
        # 右格旧板只有对齐的左接头、没有展点标记；左格接缝侧标记已连通入口。
        left = _seam_left_panel()
        right_old = panel(
            "R0",
            0,
            [node("left", 0.0, 0.5, connector=True)],
        )
        req = request(
            1,
            2,
            {"L": left, "R0": right_old},
            [
                cell(0, 0, True, ["L"]),
                cell(0, 1, False, candidates=[], old_panel="R0"),
            ],
            entrance=(0.5, 0),
            must_reach=[(1.0, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["choices"] == ["L", "R0"]
        assert result["total_cost"] == 100.0

    def test_does_not_force_buying_point_panel(self) -> None:
        # 右格同时有免费旧板与昂贵“带展点”备板时，不应被要求多买贵板。
        left = _seam_left_panel()
        right_old = panel(
            "R0", 0, [node("left", 0.0, 0.5, connector=True)]
        )
        right_pricey = panel(
            "RP",
            200,
            [
                node("left", 0.0, 0.5, connector=True),
                node("p", 0.0, 0.5),
            ],
            [link("left", "p")],
            point_ids=["p"],
        )
        req = request(
            1,
            2,
            {"L": left, "R0": right_old, "RP": right_pricey},
            [
                cell(0, 0, True, ["L"]),
                cell(0, 1, False, candidates=["RP"], old_panel="R0"),
            ],
            entrance=(0.5, 0),
            must_reach=[(1.0, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["choices"] == ["L", "R0"]
        assert result["total_cost"] == 100.0

    def test_false_missing_point_when_other_cell_only_connector(self) -> None:
        # 旧逻辑把接缝点强归右格，右格无展点就报缺失；新逻辑应认出左格标记。
        left = _seam_left_panel()
        right = panel(
            "R", 90, [node("left", 0.0, 0.5, connector=True)]
        )
        req = request(
            1,
            2,
            {"L": left, "R": right},
            [cell(0, 0, True, ["L"]), cell(0, 1, True, ["R"])],
            entrance=(0.5, 0),
            must_reach=[(1.0, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["total_cost"] == 190.0

    def test_no_marker_on_either_side_still_missing(self) -> None:
        left = panel(
            "L",
            100,
            [
                node("top", 0.5, 0.0, connector=True),
                node("right", 1.0, 0.5, connector=True),
            ],
            [link("top", "right")],
        )
        right = panel(
            "R", 90, [node("left", 0.0, 0.5, connector=True)]
        )
        req = request(
            1,
            2,
            {"L": left, "R": right},
            [cell(0, 0, True, ["L"]), cell(0, 1, True, ["R"])],
            entrance=(0.5, 0),
            must_reach=[(1.0, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is False
        assert "展点缺失" in result["reason"]
        assert result["stats"]["pruned_by_missing_point"] >= 1

    def test_connected_marker_on_either_seam_side_wins(self) -> None:
        # 接缝两侧同一坐标都有展点标记：左标记孤立、右标记经右接头跨缝接通
        # 入口时，仍应判可达（任一标记连通即可，与录入/选择顺序无关）。
        left = panel(
            "L",
            100,
            [
                node("top", 0.5, 0.0, connector=True),
                node("right", 1.0, 0.5, connector=True),
                node("sp", 1.0, 0.5),  # 与 right 同址但故意不连线 -> 孤立
            ],
            [link("top", "right")],
            point_ids=["sp"],
        )
        right = panel(
            "R",
            90,
            [
                node("left", 0.0, 0.5, connector=True),
                node("p", 0.0, 0.5),
            ],
            [link("left", "p")],
            point_ids=["p"],
        )
        req = request(
            1,
            2,
            {"L": left, "R": right},
            [cell(0, 0, True, ["L"]), cell(0, 1, True, ["R"])],
            entrance=(0.5, 0),
            must_reach=[(1.0, 0.5)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True
        assert result["total_cost"] == 190.0

    def test_grid_vertex_covered_by_four_cells(self) -> None:
        # 必达坐标在 2x2 格角 (1,1)，标记只打在左下格并接通入口。
        tl = panel(
            "TL",
            10,
            [
                node("top", 0.5, 0.0, connector=True),
                node("bottom", 0.5, 1.0, connector=True),
            ],
            [link("top", "bottom")],
        )
        bl = panel(
            "BL",
            10,
            [
                node("top", 0.5, 0.0, connector=True),
                node("right", 1.0, 0.5, connector=True),
                # 全局格角 (1,1) 对第 1 行格是右上角，局部坐标 (1,0)。
                node("corner", 1.0, 0.0),
            ],
            # top 与上方 TL 的 bottom 对齐；再经板内折线到格角展点。
            [
                link("top", "right"),
                link("right", "corner"),
            ],
            point_ids=["corner"],
        )
        tr = panel(
            "TR",
            10,
            [node("bottom", 0.5, 1.0, connector=True)],
        )
        br = panel(
            "BR",
            10,
            [
                node("top", 0.5, 0.0, connector=True),
                node("left", 0.0, 0.5, connector=True),
            ],
        )
        req = request(
            2,
            2,
            {"TL": tl, "BL": bl, "TR": tr, "BR": br},
            [
                cell(0, 0, True, ["TL"]),
                cell(0, 1, True, ["TR"]),
                cell(1, 0, True, ["BL"]),
                cell(1, 1, True, ["BR"]),
            ],
            entrance=(0.5, 0),
            must_reach=[(1.0, 1.0)],
        )
        result = Solver(req).solve()
        assert result["feasible"] is True


class TestCoLocatedMarkers:
    """同一坐标有多个展点标记时，任一可达即可，节点录入顺序不影响结果。"""

    @staticmethod
    def _dup_panel(order: str) -> object:
        good = node("good", 0.5, 0.5)
        bad = node("bad", 0.5, 0.5)
        top = node("top", 0.5, 0.0, connector=True)
        nodes = [top, bad, good] if order == "bad_first" else [top, good, bad]
        return panel(
            "DUP",
            10,
            nodes,
            [link("top", "good")],  # bad 孤立
            point_ids=["good", "bad"],
        )

    def test_any_marker_reachable(self) -> None:
        for order in ("bad_first", "good_first"):
            req = request(
                1,
                1,
                {"DUP": self._dup_panel(order)},
                [cell(0, 0, True, ["DUP"])],
                entrance=(0.5, 0),
                must_reach=[(0.5, 0.5)],
            )
            result = Solver(req).solve()
            assert result["feasible"] is True, order
            assert result["total_cost"] == 10.0

    def test_order_permutations_identical(self) -> None:
        import itertools

        base_nodes = [
            node("top", 0.5, 0.0, connector=True),
            node("a", 0.5, 0.5),
            node("b", 0.5, 0.5),
            node("c", 0.5, 0.5),
        ]
        outcomes = set()
        for perm in itertools.permutations(base_nodes):
            p = panel(
                "DUP",
                10,
                list(perm),
                [link("top", "c")],
                point_ids=["a", "b", "c"],
            )
            req = request(
                1,
                1,
                {"DUP": p},
                [cell(0, 0, True, ["DUP"])],
                entrance=(0.5, 0),
                must_reach=[(0.5, 0.5)],
            )
            res = Solver(req).solve()
            outcomes.add((res["feasible"], res.get("total_cost")))
        assert outcomes == {(True, 10.0)}
