import numpy as np
import scipy.constants as sc
import vtk

from visualization import RenderItem, RenderStyle

class Wire:
    """
    Straight current-carrying filament between two points.
    all length values are in meters.
    """

    def __init__(self, p1: np.ndarray,  p2: np.ndarray, I: float = 1.0):
        """
        Current I [A] is positive from r1 to r2.
        """
        if p1.shape != (3,):
            raise ValueError("p1 must contain three coordinates")
        if p2.shape != (3,):
            raise ValueError("p2 must contain three coordinates")
        self.p1 = np.array(p1, dtype=np.float64, copy=True)
        self.p2 = np.array(p2, dtype=np.float64, copy=True)
        if np.linalg.norm(self.p2 - self.p1) < 1e-6:
            raise ValueError("p1 and p2 must be distinct")
        self.I = float(I)
        if not np.isfinite(self.I):
            raise ValueError("I must be finite")
        segment = self.p2 - self.p1
        self.length = np.linalg.norm(segment)
        self.u = segment / self.length

    def B_field(self, point):
        """
        Compute the magnetic flux density B [T] ([V s/m²]) at point [m].
        Closed analytic formula for a finite straight filament.
        Observation points on the segment, including endpoints, are excluded.
        """
        r = np.asarray(point, dtype=float)
        if r.shape != (3,) or not np.all(np.isfinite(r)):
            raise ValueError("point must contain three finite coordinates")

        a = np.dot(r - self.p1, self.u)
        b = a - self.length
        rho_vec = (r - self.p1) - a * self.u
        rho = np.linalg.norm(rho_vec)

        if rho <= 1e-6 and -1e-6 <= a <= self.length+1e-6:
            raise ValueError("point must not lie on the wire segment")
        if rho <= 1e-6:
            return np.zeros(3)

        prefactor = np.cross(self.u, rho_vec)
        scale = (a / (rho**2 * np.sqrt(rho**2 + a**2)))
        scale -= (b / (rho**2 * np.sqrt(rho**2 + b**2)))
        
        return sc.mu_0 * self.I * prefactor * scale / (4 * np.pi)


class WireLoop:
    """
    Closed loop of straight current-carrying wire segments.
    """

    def __init__(self, points: list[np.ndarray], I: float = 1.0):
        """
        Build wires between consecutive points and from last to first.
        Current I [A] is positive along the point ordering.
        """
        if not isinstance(points, list):
            raise TypeError("points must be a list of 3D points")
        if len(points) < 3:
            raise ValueError("points must contain at least three 3D points")

        self.points = []
        for i, point in enumerate(points):
            p = np.asarray(point, dtype=float)
            if p.shape != (3,) or not np.all(np.isfinite(p)):
                raise ValueError(f"points[{i}] must contain three finite coordinates")
            self.points.append(np.array(p, copy=True))

        self.I = float(I)
        if not np.isfinite(self.I):
            raise ValueError("I must be finite")

        self.wires = []
        for i in range(len(self.points)):
            p1 = self.points[i]
            p2 = self.points[(i + 1) % len(self.points)]
            self.wires.append(Wire(p1, p2, self.I))

    def B_field(self, point: np.ndarray) -> np.ndarray:
        """
        Compute the magnetic flux density B [T] at point [m] from all loop segments.
        """
        field = np.zeros(3, dtype=float)
        for wire in self.wires:
            field += wire.B_field(point)
        return field

    def visualize(self, style: RenderStyle | None = None) -> RenderItem:
        """
        Return a RenderItem for the wire-loop centerline as a closed polyline.
        """
        if style is None:
            style = RenderStyle(color=(1.0, 0.6, 0.1), line_width=3.0, representation="wireframe")

        points = vtk.vtkPoints()
        for p in self.points:
            points.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

        polyline = vtk.vtkPolyLine()
        polyline.GetPointIds().SetNumberOfIds(len(self.points) + 1)
        for i in range(len(self.points)):
            polyline.GetPointIds().SetId(i, i)
        polyline.GetPointIds().SetId(len(self.points), 0)

        lines = vtk.vtkCellArray()
        lines.InsertNextCell(polyline)

        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetLines(lines)

        return RenderItem(dataset=polydata, style=style, name="WireLoop")