import numpy as np
import scipy.constants as sc

from panel import FlatPanel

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
        """Return the magnetic flux density [T] at point r."""
        field = 0.0
        for pan in self.panels:
            field += np.cross(self.J, pan.normal) * pan.one_over_R_integral(r)
        # the end segments need to be added because the direction of the current density
        # vector may jump between adjacent segments
        field += np.cross(self.J, self.exit.normal) * self.exit.one_over_R_integral(r)
        # the entrance face has a normal vector pointing inside the volume
        field -= np.cross(self.J, self.entrance.normal) * self.entrance.one_over_R_integral(r)
        return sc.mu_0 * field / (4 * np.pi)
