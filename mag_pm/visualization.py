from dataclasses import dataclass
from collections.abc import Iterable
import sys
import vtk


@dataclass(frozen=True)
class RenderStyle:
    """
    Visual styling for one renderable object.
    """
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    opacity: float = 1.0
    line_width: float = 2.0
    representation: str = "surface"
    visible: bool = True
    pickable: bool = True


@dataclass(frozen=True)
class RenderItem:
    """
    Geometry plus style description consumed by Visualization.
    """
    dataset: vtk.vtkDataObject
    style: RenderStyle = RenderStyle()
    name: str = ""


class Visualization:
    """
    Owns the VTK renderer, window, and interactor lifecycle.
    """

    def __init__(self):
        """
        Create a VTK scene with interactive camera controls.
        """
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.53, 0.81, 0.98)

        self.rw = vtk.vtkRenderWindow()
        self.rw.AddRenderer(self.ren)
        self.rw.SetSize(1200, 900)

        self.iren = vtk.vtkRenderWindowInteractor()
        self.iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.iren.SetRenderWindow(self.rw)
        self._closed = False
        self._has_rendered = False
        self._actors = []

        self.rw.AddObserver("WindowCloseEvent", self.close)
        self.iren.AddObserver("ExitEvent", self.close)

    def close(self, *_):
        """
        Display the last view in a notebook, then finalize the render window.
        """
        if self._closed:
            return
        self._closed = True
        self.iren.TerminateApp()
        try:
            self._display_snapshot()
        finally:
            self.rw.Finalize()

    def _display_snapshot(self):
        """Publish the current render-window image in an active IPython notebook."""
        ipython = sys.modules.get("IPython")
        if not self._has_rendered or ipython is None:
            return
        shell = ipython.get_ipython()
        if shell is None or not hasattr(shell, "kernel"):
            return

        window_image = vtk.vtkWindowToImageFilter()
        window_image.SetInput(self.rw)
        window_image.ReadFrontBufferOn()
        window_image.SetInputBufferTypeToRGB()
        window_image.Update()

        png_writer = vtk.vtkPNGWriter()
        png_writer.SetInputConnection(window_image.GetOutputPort())
        png_writer.WriteToMemoryOn()
        png_writer.Write()

        from vtk.util.numpy_support import vtk_to_numpy
        from IPython.display import Image, display

        png_data = vtk_to_numpy(png_writer.GetResult()).tobytes()
        display(Image(data=png_data, format="png"))

    def _build_actor(self, item: RenderItem):
        """
        Create and configure a VTK actor from one RenderItem.
        """
        if isinstance(item.dataset, vtk.vtkPolyData):
            mapper = vtk.vtkPolyDataMapper()
        elif isinstance(item.dataset, vtk.vtkDataSet):
            mapper = vtk.vtkDataSetMapper()
        else:
            raise TypeError("RenderItem.dataset must be vtkPolyData or vtkDataSet")
        mapper.SetInputData(item.dataset)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        prop = actor.GetProperty()
        prop.SetColor(*item.style.color)
        prop.SetOpacity(item.style.opacity)
        prop.SetLineWidth(item.style.line_width)
        if item.style.representation == "surface":
            prop.SetRepresentationToSurface()
        elif item.style.representation == "wireframe":
            prop.SetRepresentationToWireframe()
        elif item.style.representation == "points":
            prop.SetRepresentationToPoints()
        else:
            raise ValueError("representation must be one of: surface, wireframe, points")

        actor.SetVisibility(item.style.visible)
        actor.SetPickable(item.style.pickable)
        return actor

    def add_object(self, obj):
        """
        Add one object, a render-item iterable,
        or a renderable object to the scene.
        """
        if isinstance(obj, RenderItem):
            items = [obj]
        elif hasattr(obj, "to_render_items") and callable(obj.to_render_items):
            items = list(obj.to_render_items())
        elif isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
            items = list(obj)
        else:
            raise TypeError("obj must be a RenderItem, iterable of RenderItem, or expose to_render_items()")

        if not items:
            return []

        for item in items:
            if not isinstance(item, RenderItem):
                raise TypeError("all render items must be RenderItem instances")
            actor = self._build_actor(item)
            self.ren.AddActor(actor)
            self._actors.append(actor)

        return self._actors[-len(items):]

    def show(self):
        """
        Render the scene and run the interactor until the window closes.
        """
        self._closed = False
        self.iren.Initialize()
        self.rw.Render()
        self._has_rendered = True
        self.iren.Start()
        self.close()