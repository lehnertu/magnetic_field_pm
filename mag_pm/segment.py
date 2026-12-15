import numpy as np
import scipy.constants as sc
import vtk

from panel import FlatPanel
from visualization import RenderItem, RenderStyle

class ConductorSegment:
    """
    A segment of a conductor with constant cross section.
    """
    def __init__(self, entrance: FlatPanel, exit: FlatPanel):
        """
        Create a segment from 2 panels describing
        the entrance and exit of the conductor segment.

        The panels should be defined in counter-clockwise order
        around the axis of the segment. The axis is the line connecting
        the centers of input and output panels. The normal of the entrance panel
        should point towards the exit panel, and the normal of the exit panel
        should point away from the entrance panel.
        """
        if not isinstance(entrance, FlatPanel) or not isinstance(exit, FlatPanel):
            raise TypeError("entrance and exit must be FlatPanel instances")

        axis = exit.center - entrance.center
        self.length = np.linalg.norm(axis)
        if self.length == 0:
            raise ValueError("entrance and exit panels must have distinct centers")
        self.axis = axis / self.length
        self.center = 0.5*(exit.center + entrance.center)
        self.cross_section = entrance.area * abs(np.dot(entrance.normal, self.axis))
        exit_cs = exit.area * abs(np.dot(exit.normal, self.axis))
        if not np.isclose(self.cross_section, exit_cs, atol=1e-6, rtol=1e-4):
            raise ValueError("entrance and exit panels must have the same cross section area")
        
        if np.dot(entrance.normal, self.axis) <= 0:
            raise ValueError("entrance panel normal must point in axis direction.")
        if np.dot(exit.normal, self.axis) <= 0:
            raise ValueError("exit panel normal must point in axis direction.")

        self.entrance = entrance
        self.exit = exit
        p1, p2, p3, p4 = entrance.points
        q1, q2, q3, q4 = exit.points
        self.f1 = FlatPanel(p1, p2, q2, q1)
        self.f2 = FlatPanel(p2, p3, q3, q2)
        self.f3 = FlatPanel(p3, p4, q4, q3)
        self.f4 = FlatPanel(p4, p1, q1, q4)
        self.panels = [self.f1, self.f2, self.f3, self.f4]
        
    def set_current(self, I: float):
        if not isinstance(I, (int, float)) or not np.isfinite(I):
            raise ValueError("the current must be a finite number")
        self.I = I
        self.J = I/self.cross_section * self.axis

    def B_field(self, r: np.ndarray) -> np.ndarray:
        """
        Return the magnetic flux density [T] at point r.
        """
        field = 0.0
        for pan in self.panels:
            field += np.cross(self.J, pan.normal) * pan.one_over_R_integral(r)
        # the end segments need to be added because the direction of the current density
        # vector may jump between adjacent segments
        field += np.cross(self.J, self.exit.normal) * self.exit.one_over_R_integral(r)
        # the entrance face has a normal vector pointing inside the volume
        field -= np.cross(self.J, self.entrance.normal) * self.entrance.one_over_R_integral(r)
        return sc.mu_0 * field / (4 * np.pi)

    def visualize(
        self,
        face_style: RenderStyle = RenderStyle(color=(1.0, 0.5, 0.0), opacity=0.5),
        panel_line_style: RenderStyle | None = None,
        normal_style: RenderStyle | None = None,
        current_density_style: RenderStyle | None = None,
    ) -> list[RenderItem]:
        """
        Return render items for the segment faces and optional line overlays.

        Panel normals and current density are shown as geometry-scaled lines;
        their lengths do not represent vector magnitudes.
        """
        render_items = []

        face_points = vtk.vtkPoints()
        face_polygons = vtk.vtkCellArray()
        for panel in self.panels:
            point_ids = vtk.vtkIdList()
            for point in panel.points:
                point_ids.InsertNextId(
                    face_points.InsertNextPoint(
                        float(point[0]), float(point[1]), float(point[2])
                    )
                )
            face_polygons.InsertNextCell(point_ids)

        faces = vtk.vtkPolyData()
        faces.SetPoints(face_points)
        faces.SetPolys(face_polygons)
        render_items.append(RenderItem(faces, face_style, "ConductorSegment faces"))

        if panel_line_style is not None:
            line_points = vtk.vtkPoints()
            lines = vtk.vtkCellArray()
            for panel in self.panels:
                for i in range(4):
                    start = panel.points[i]
                    end = panel.points[(i + 1) % 4]
                    start_id = line_points.InsertNextPoint(
                        float(start[0]), float(start[1]), float(start[2])
                    )
                    end_id = line_points.InsertNextPoint(
                        float(end[0]), float(end[1]), float(end[2])
                    )
                    line = vtk.vtkLine()
                    line.GetPointIds().SetId(0, start_id)
                    line.GetPointIds().SetId(1, end_id)
                    lines.InsertNextCell(line)

            panel_lines = vtk.vtkPolyData()
            panel_lines.SetPoints(line_points)
            panel_lines.SetLines(lines)
            render_items.append(
                RenderItem(panel_lines, panel_line_style, "ConductorSegment panel lines")
            )

        if normal_style is not None:
            normal_points = vtk.vtkPoints()
            normal_lines = vtk.vtkCellArray()
            normal_length = 0.15 * max(self.length, np.sqrt(self.cross_section))
            for panel in self.panels:
                start = panel.center
                end = start + normal_length * panel.normal
                start_id = normal_points.InsertNextPoint(
                    float(start[0]), float(start[1]), float(start[2])
                )
                end_id = normal_points.InsertNextPoint(
                    float(end[0]), float(end[1]), float(end[2])
                )
                line = vtk.vtkLine()
                line.GetPointIds().SetId(0, start_id)
                line.GetPointIds().SetId(1, end_id)
                normal_lines.InsertNextCell(line)

            normals = vtk.vtkPolyData()
            normals.SetPoints(normal_points)
            normals.SetLines(normal_lines)
            render_items.append(
                RenderItem(normals, normal_style, "ConductorSegment panel normals")
            )

        if current_density_style is not None:
            if not hasattr(self, "J"):
                raise ValueError(
                    "set the segment current before visualizing its current density"
                )

            current_density_points = vtk.vtkPoints()
            current_density_lines = vtk.vtkCellArray()
            start = self.center
            magnitude = np.linalg.norm(self.J)
            vector_length = 0.15 * max(self.length, np.sqrt(self.cross_section))
            end = start.copy()
            if magnitude > 0:
                end += vector_length * self.J / magnitude

            start_id = current_density_points.InsertNextPoint(
                float(start[0]), float(start[1]), float(start[2])
            )
            end_id = current_density_points.InsertNextPoint(
                float(end[0]), float(end[1]), float(end[2])
            )
            current_density_line = vtk.vtkLine()
            current_density_line.GetPointIds().SetId(0, start_id)
            current_density_line.GetPointIds().SetId(1, end_id)
            current_density_lines.InsertNextCell(current_density_line)

            current_density = vtk.vtkPolyData()
            current_density.SetPoints(current_density_points)
            current_density.SetLines(current_density_lines)
            render_items.append(
                RenderItem(
                    current_density,
                    current_density_style,
                    "ConductorSegment current density",
                )
            )

        return render_items
