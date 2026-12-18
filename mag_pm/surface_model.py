from __future__ import annotations

from collections import Counter, defaultdict
from math import acos, degrees, isfinite, sqrt
from pathlib import Path

import vtk

from visualization import RenderItem, RenderStyle


class SurfaceValidationError(ValueError):
    """
    Raised when a surface fails validation required by an operation.
    """
    def __init__(self, message: str, report: dict | None = None) -> None:
        super().__init__(message)
        self.report = report


class SurfaceModel(vtk.vtkPolyData):
    """
    VTK surface mesh with import, cleanup, validation,
    and visualization helpers.
    """

    POINT_MERGE_TOL_REL = 1e-6

    def __init__(self, initial_polydata: vtk.vtkPolyData | None = None) -> None:
        """
        Create an empty surface model or copy an existing polydata mesh.
        """
        super().__init__()
        self._not_two_neighbor_edge_refs: list[tuple[int, int]] = []
        self._feature_edge_refs: list[tuple[int, int]] = []
        if initial_polydata is not None:
            if not isinstance(initial_polydata, vtk.vtkPolyData):
                raise TypeError("initial_polydata must be a vtkPolyData instance")
            self.DeepCopy(initial_polydata)

    @classmethod
    def from_stl(cls, stl_path: Path) -> SurfaceModel:
        """
        Read an STL file into a new surface model.
        """
        stl_path = Path(stl_path).resolve()
        if not stl_path.exists():
            raise FileNotFoundError(f"STL file not found: {stl_path}")

        reader = vtk.vtkSTLReader()
        reader.SetFileName(str(stl_path))
        reader.Update()
        polydata = reader.GetOutput()
        if polydata is None or polydata.GetNumberOfPoints() == 0:
            raise ValueError(f"Failed to read STL or STL is empty: {stl_path}")

        return cls(polydata)

    def triangulate_and_clean(
        self,
        merge_tol_rel: float = POINT_MERGE_TOL_REL,
    ) -> None:
        """
        Triangulate and merge points in place, raising if the result is not Gmsh-ready.

        Filters and validation run on temporary data first. The model is replaced
        only after the candidate passes validation, so a failure leaves this
        instance unchanged. `merge_tol_rel` is the point-merging tolerance as a
        fraction of the surface bounding-box diagonal.
        """
        if not isfinite(merge_tol_rel) or merge_tol_rel < 0:
            raise ValueError("merge_tol_rel must be finite and non-negative")
        if self.GetNumberOfPoints() == 0:
            raise ValueError("cannot clean an empty surface")

        triangle_filter = vtk.vtkTriangleFilter()
        triangle_filter.SetInputData(self)
        triangle_filter.PassLinesOff()
        triangle_filter.PassVertsOff()
        triangle_filter.Update()

        triangulated = triangle_filter.GetOutput()
        bounds = triangulated.GetBounds()
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        dz = bounds[5] - bounds[4]
        diagonal = sqrt(dx * dx + dy * dy + dz * dz)
        absolute_tolerance = max(diagonal * merge_tol_rel, 1e-15)

        clean_filter = vtk.vtkCleanPolyData()
        clean_filter.SetInputData(triangulated)
        clean_filter.PointMergingOn()
        clean_filter.ToleranceIsAbsoluteOn()
        clean_filter.SetAbsoluteTolerance(absolute_tolerance)
        clean_filter.ConvertLinesToPointsOff()
        clean_filter.ConvertPolysToLinesOff()
        clean_filter.ConvertStripsToPolysOn()
        clean_filter.Update()

        candidate = type(self)(clean_filter.GetOutput())
        report = candidate.sanity_check()
        if not report["is_gmsh_ready"]:
            reasons = self._gmsh_readiness_failure_reasons(report)
            raise SurfaceValidationError(
                "Cleaned surface is not Gmsh-ready: " + "; ".join(reasons),
                report=report,
            )

        self.DeepCopy(candidate)
        self._not_two_neighbor_edge_refs = candidate.get_not_two_neighbor_edge_refs()
        self._feature_edge_refs = candidate.get_feature_edge_refs()

    @staticmethod
    def _gmsh_readiness_failure_reasons(report: dict) -> list[str]:
        """
        Describe why a topology report does not satisfy
        the Gmsh requirements.
        """
        reasons: list[str] = []
        if not report.get("is_single_component", False):
            reasons.append(f"connected_components={report.get('connected_components')}")
        if not report.get("has_no_isolated_geometry", False):
            reasons.append(
                "isolated topology present "
                f"(verts={report.get('verts')}, lines={report.get('lines')}, "
                f"strips={report.get('strips')}, "
                f"isolated_points={report.get('isolated_points')})"
            )
        if not report.get("is_two_manifold_surface", False):
            reasons.append(
                f"edges_not_two_triangles={report.get('edges_not_two_triangles')}"
            )
        if int(report.get("duplicate_faces", 0)) > 0:
            reasons.append(f"duplicate_faces={report.get('duplicate_faces')}")
        if int(report.get("non_triangle_cells", 0)) > 0:
            reasons.append(f"non_triangle_cells={report.get('non_triangle_cells')}")
        if not reasons:
            reasons.append("unknown cleanup failure")
        return reasons

    def visualize(
        self,
        style: RenderStyle = RenderStyle(),
        feature_edge_style: RenderStyle | None = None,
        invalid_edge_style: RenderStyle | None = None,
    ) -> list[RenderItem]:
        """
        Return render items for the surface and optional edge overlays.
        """
        items = [RenderItem(self, style, "SurfaceModel")]
        if feature_edge_style is not None:
            feature_edges = self._build_edge_polydata(self.extract_feature_edge_refs())
            if feature_edges.GetNumberOfLines():
                items.append(
                    RenderItem(feature_edges, feature_edge_style, "SurfaceModel feature edges")
                )
        if invalid_edge_style is not None:
            self.sanity_check()
            invalid_edges = self._build_edge_polydata(
                self.get_not_two_neighbor_edge_refs()
            )
            if invalid_edges.GetNumberOfLines():
                items.append(
                    RenderItem(invalid_edges, invalid_edge_style, "SurfaceModel invalid edges")
                )
        return items

    def export_stl(self, stl_path: Path) -> None:
        """
        Write this surface model to an STL file.
        """
        stl_path = Path(stl_path).resolve()
        stl_path.parent.mkdir(parents=True, exist_ok=True)

        writer = vtk.vtkSTLWriter()
        writer.SetFileName(str(stl_path))
        writer.SetInputData(self)
        if writer.Write() != 1:
            raise RuntimeError(f"Failed to export STL: {stl_path}")

    def get_not_two_neighbor_edge_refs(self) -> list[tuple[int, int]]:
        """
        Return edges that do not have exactly two incident triangles.
        """
        return list(self._not_two_neighbor_edge_refs)

    def get_feature_edge_refs(self) -> list[tuple[int, int]]:
        """
        Return cached sharp-edge point-id pairs.
        """
        return list(self._feature_edge_refs)

    def _build_edge_polydata(
        self,
        edge_refs: list[tuple[int, int]],
    ) -> vtk.vtkPolyData:
        """
        Build line polydata from point-id edge pairs.
        """
        edge_polydata = vtk.vtkPolyData()
        edge_polydata.SetPoints(self.GetPoints())

        lines = vtk.vtkCellArray()
        for point_a, point_b in edge_refs:
            line = vtk.vtkLine()
            line.GetPointIds().SetId(0, point_a)
            line.GetPointIds().SetId(1, point_b)
            lines.InsertNextCell(line)
        edge_polydata.SetLines(lines)
        return edge_polydata

    @staticmethod
    def _triangle_normal(
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """
        Compute a normalized triangle normal.
        """
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        magnitude = sqrt(nx * nx + ny * ny + nz * nz)
        if magnitude == 0.0:
            return (0.0, 0.0, 0.0)
        return (nx / magnitude, ny / magnitude, nz / magnitude)

    def extract_feature_edge_refs(
        self,
        feature_angle_deg: float = 20.0,
    ) -> list[tuple[int, int]]:
        """
        Cache and return manifold edges whose dihedral angle
        meets the threshold.
        """
        if not isfinite(feature_angle_deg) or not 0 <= feature_angle_deg <= 180:
            raise ValueError("feature_angle_deg must be between 0 and 180 degrees")

        edge_to_cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        cell_normals: dict[int, tuple[float, float, float]] = {}
        for cell_id in range(self.GetNumberOfCells()):
            cell = self.GetCell(cell_id)
            if cell.GetNumberOfPoints() != 3:
                continue

            point_ids = [cell.GetPointId(i) for i in range(3)]
            points = [self.GetPoint(point_id) for point_id in point_ids]
            cell_normals[cell_id] = self._triangle_normal(*points)
            for a, b in (
                (point_ids[0], point_ids[1]),
                (point_ids[1], point_ids[2]),
                (point_ids[2], point_ids[0]),
            ):
                edge_to_cells[tuple(sorted((a, b)))].append(cell_id)

        feature_edges = []
        for edge, cell_ids in edge_to_cells.items():
            if len(cell_ids) != 2:
                continue
            normal_a = cell_normals[cell_ids[0]]
            normal_b = cell_normals[cell_ids[1]]
            dot = max(
                -1.0,
                min(1.0, sum(a * b for a, b in zip(normal_a, normal_b))),
            )
            if degrees(acos(dot)) >= feature_angle_deg:
                feature_edges.append(edge)

        self._feature_edge_refs = feature_edges
        return self.get_feature_edge_refs()

    def sanity_check(self) -> dict:
        """
        Return topology checks relevant to closed-surface volume meshing.
        """
        report: dict = {
            "points": self.GetNumberOfPoints(),
            "cells": self.GetNumberOfCells(),
            "verts": self.GetNumberOfVerts(),
            "lines": self.GetNumberOfLines(),
            "strips": self.GetNumberOfStrips(),
            "polys": self.GetNumberOfPolys(),
        }

        connectivity = vtk.vtkPolyDataConnectivityFilter()
        connectivity.SetInputData(self)
        connectivity.SetExtractionModeToAllRegions()
        connectivity.ColorRegionsOn()
        connectivity.Update()
        report["connected_components"] = connectivity.GetNumberOfExtractedRegions()

        edge_use_count: dict[tuple[int, int], int] = defaultdict(int)
        used_points: set[int] = set()
        face_count: Counter[tuple[int, int, int]] = Counter()
        non_triangle_cells = 0

        for cell_id in range(self.GetNumberOfCells()):
            cell = self.GetCell(cell_id)
            if cell.GetNumberOfPoints() != 3:
                non_triangle_cells += 1
                continue

            p0, p1, p2 = (cell.GetPointId(i) for i in range(3))
            used_points.update((p0, p1, p2))
            face_count[tuple(sorted((p0, p1, p2)))] += 1
            for a, b in ((p0, p1), (p1, p2), (p2, p0)):
                edge_use_count[tuple(sorted((a, b)))] += 1

        report["non_triangle_cells"] = non_triangle_cells
        report["isolated_points"] = self.GetNumberOfPoints() - len(used_points)
        not_two_neighbor_edges = sum(count != 2 for count in edge_use_count.values())
        duplicate_faces = sum(count > 1 for count in face_count.values())
        report["edges_not_two_triangles"] = not_two_neighbor_edges
        report["duplicate_faces"] = duplicate_faces

        self._not_two_neighbor_edge_refs = [
            edge for edge, count in edge_use_count.items() if count != 2
        ]
        self.extract_feature_edge_refs()
        report["not_two_neighbor_edge_refs"] = self.get_not_two_neighbor_edge_refs()
        report["feature_edge_refs"] = self.get_feature_edge_refs()
        report["feature_edges"] = len(report["feature_edge_refs"])

        report["is_single_component"] = report["connected_components"] == 1
        report["is_watertight"] = not_two_neighbor_edges == 0
        report["has_no_isolated_geometry"] = (
            report["isolated_points"] == 0
            and report["lines"] == 0
            and report["verts"] == 0
            and report["strips"] == 0
        )
        report["has_only_polys"] = (
            report["verts"] == 0 and report["lines"] == 0 and report["strips"] == 0
        )
        report["is_two_manifold_surface"] = not_two_neighbor_edges == 0
        report["is_gmsh_ready"] = (
            report["is_single_component"]
            and report["has_no_isolated_geometry"]
            and report["is_two_manifold_surface"]
            and duplicate_faces == 0
            and non_triangle_cells == 0
        )
        return report

    def quality_check(
        self,
        max_aspect_ratio: float = 25.0,
        min_triangle_area_rel: float = 1e-14,
    ) -> tuple[bool, dict]:
        """
        Return whether topology and triangle-quality checks pass,
        with a report.
        """
        if not isfinite(max_aspect_ratio) or max_aspect_ratio <= 0:
            raise ValueError("max_aspect_ratio must be finite and positive")
        if not isfinite(min_triangle_area_rel) or min_triangle_area_rel < 0:
            raise ValueError("min_triangle_area_rel must be finite and non-negative")

        topology_report = self.sanity_check()
        bounds = self.GetBounds()
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        dz = bounds[5] - bounds[4]
        diagonal = sqrt(dx * dx + dy * dy + dz * dz)
        area_epsilon = max(diagonal * diagonal * min_triangle_area_rel, 1e-30)

        triangle_cells = 0
        degenerate_triangles = 0
        large_aspect_triangles = 0
        min_area = float("inf")
        max_area = 0.0
        area_sum = 0.0
        min_aspect = float("inf")
        max_aspect = 0.0
        aspect_sum = 0.0
        aspect_count = 0

        for cell_id in range(self.GetNumberOfCells()):
            cell = self.GetCell(cell_id)
            if cell.GetNumberOfPoints() != 3:
                continue

            triangle_cells += 1
            p0, p1, p2 = (self.GetPoint(cell.GetPointId(i)) for i in range(3))
            edges = (
                sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3))),
                sqrt(sum((p2[i] - p1[i]) ** 2 for i in range(3))),
                sqrt(sum((p0[i] - p2[i]) ** 2 for i in range(3))),
            )
            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            area = 0.5 * sqrt(
                (uy * vz - uz * vy) ** 2
                + (uz * vx - ux * vz) ** 2
                + (ux * vy - uy * vx) ** 2
            )
            min_area = min(min_area, area)
            max_area = max(max_area, area)
            area_sum += area
            if area <= area_epsilon:
                degenerate_triangles += 1

            shortest = min(edges)
            aspect = float("inf") if shortest <= 1e-30 else max(edges) / shortest
            if aspect > max_aspect_ratio:
                large_aspect_triangles += 1
            if isfinite(aspect):
                min_aspect = min(min_aspect, aspect)
                max_aspect = max(max_aspect, aspect)
                aspect_sum += aspect
                aspect_count += 1

        if triangle_cells == 0:
            min_area = 0.0
        if aspect_count == 0:
            min_aspect = 0.0

        report = {
            "topology": topology_report,
            "triangle_cells": triangle_cells,
            "degenerate_triangles": degenerate_triangles,
            "large_aspect_triangles": large_aspect_triangles,
            "max_aspect_ratio_allowed": max_aspect_ratio,
            "min_triangle_area_eps": area_epsilon,
            "min_triangle_area": min_area,
            "max_triangle_area": max_area,
            "mean_triangle_area": area_sum / triangle_cells if triangle_cells else 0.0,
            "min_aspect_ratio": min_aspect,
            "max_aspect_ratio": max_aspect,
            "mean_aspect_ratio": aspect_sum / aspect_count if aspect_count else 0.0,
        }
        report["is_good"] = (
            bool(topology_report["is_gmsh_ready"])
            and degenerate_triangles == 0
            and large_aspect_triangles == 0
        )
        return report["is_good"], report

    @staticmethod
    def print_sanity_report(report: dict) -> None:
        """
        Print a concise summary from a `sanity_check()` report.
        """
        print("\nSurface sanity check")
        print("-" * 60)
        print(f"Points:                 {report['points']}")
        print(f"Cells:                  {report['cells']}")
        print(f"Verts:                  {report['verts']}")
        print(f"Lines:                  {report['lines']}")
        print(f"Strips:                 {report['strips']}")
        print(f"Only polys topology:    {report['has_only_polys']}")
        print(f"Connected components:   {report['connected_components']}")
        print(f"Isolated points:        {report['isolated_points']}")
        print(f"Feature edges (>20°):   {report['feature_edges']}")
        print(f"Edges != 2 triangles:   {report['edges_not_two_triangles']}")
        print(f"Duplicate faces:        {report['duplicate_faces']}")
        print(f"Non-triangle cells:     {report['non_triangle_cells']}")
        print(f"Gmsh-ready surface:     {report['is_gmsh_ready']}")
        print("-" * 60)
