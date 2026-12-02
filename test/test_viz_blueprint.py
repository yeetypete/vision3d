"""Tests for :mod:`vision3d.viz._blueprint`."""

import pytest
import rerun.blueprint as rrb

from vision3d.viz import camera_grid, fusion_layout


def _panels(grid: rrb.Grid) -> list[rrb.Spatial2DView]:
    contents = list(grid.contents)
    panels = [panel for panel in contents if isinstance(panel, rrb.Spatial2DView)]
    assert len(panels) == len(contents)
    return panels


class TestCameraGrid:
    def test_defaults_to_one_row_in_tensor_order(self) -> None:
        grid = camera_grid(["front", "left", "right"])
        assert grid.grid_columns == 3
        panels = _panels(grid)
        assert [panel.name for panel in panels] == ["front", "left", "right"]
        assert [panel.origin for panel in panels] == [
            "/world/cam_0",
            "/world/cam_1",
            "/world/cam_2",
        ]

    def test_lays_out_panels_row_major(self) -> None:
        grid = camera_grid(["front", "left", "right"], [[1, 0], [2]])
        # The widest row sets the number of columns.
        assert grid.grid_columns == 2
        assert [panel.name for panel in _panels(grid)] == ["left", "front", "right"]

    @pytest.mark.parametrize("index", [-1, 2])
    def test_out_of_range_index_raises(self, index: int) -> None:
        with pytest.raises(ValueError, match="out of range for 2 cameras"):
            camera_grid(["front", "left"], [[0, index]])

    def test_overlays_boxes(self) -> None:
        (panel,) = _panels(camera_grid(["front"]))
        assert panel.contents == [
            "+ $origin/**",
            "+ /world/gt/boxes/**",
            "+ /world/pred/boxes/**",
        ]

    def test_no_overlays(self) -> None:
        (panel,) = _panels(camera_grid(["front"], overlay_entities=None))
        assert panel.contents == ["+ $origin/**"]


class TestFusionLayout:
    def test_stacks_lidar_view_over_camera_grid(self) -> None:
        view, cameras = fusion_layout(["front"], entity_prefix="scene").contents
        assert isinstance(view, rrb.Spatial3DView)
        assert view.origin == "/scene"
        assert isinstance(cameras, rrb.Grid)
        (panel,) = _panels(cameras)
        assert panel.origin == "/scene/cam_0"
        assert panel.contents == [
            "+ $origin/**",
            "+ /scene/gt/boxes/**",
            "+ /scene/pred/boxes/**",
        ]
