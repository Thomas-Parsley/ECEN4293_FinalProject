import numpy as np
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider


def natural_cubic_spline(x, F):
    #only creates a new array if needed so thats cool
    x = np.asarray(x, float)
    F = np.asarray(F, float)
    n = len(x)
    # gives the widths of the intervals in arrray
    ho = x[1:] - x[:-1]

    #Lab 5 was like this
    #D = (h[i] + h[i+1])
    
    #     [ 1    0    0    0    0  ]
    #     [ h0   D1   h1   0    0  ]
    # A = [ 0    h1   D2   h2   0  ]
    #     [ 0    0    h2   D3   h3 ]
    #     [ 0    0    0    0    1  ]

    #A[0] (above): [ 0   0   h1  h2  h3 ]
    #A[1] (middle): [ 1   D1  D2  D3  1  ]
    #A[2] (below): [ h0  h1  h2  0   0  ]

    #This stuff removes the zerosa and just has A be the 3 imporant diagnols
    A = np.zeros((3, n))
    #first and last ones
    A[1, 0] = A[1, -1] = 1
    #middle one not including the first and last ones
    A[1, 1:-1] = 2 * (ho[:-1] + ho[1:])
    #bottom diagnols
    A[0, 2:] = ho[1:]
    #top diagnols
    A[2, :-2] = ho[:-1]

    #y from lab 5 = B now, but same shape as F so that it is good
    B = np.zeros_like(F)
    #turns to columns because it needs it that way
    ht = ho[:, None]
    #like the y values for i, but over all the array
    B[1:-1] = 3 * ((F[2:] - F[1:-1]) / ht[1:] - (F[1:-1] - F[:-2]) / ht[:-1])

    #getting the coeffs from solving it
    #since the A vector is representing the diagnol one, the 1, 1 tels it
    #that there is also one above and below, essentially telling it that the
    # A[0] = above, A[1] = middle, and A[2] = below
    c = solve_banded((1, 1), A, B)

    #rest of the equations given by the book
    a = F[:-1] # book equation 18.11
    b = (F[1:] - F[:-1]) / ht - ht * (2 * c[:-1] + c[1:]) / 3 # book 18.21
    d = (c[1:] - c[:-1]) / (3 * ht) # book 18.18
    c = c[:-1] # drop the extra last c
    #return a, b, c, d #all the abcd values are now gotten

    #makes a function using the coeffs to call 
    def spline_function(x_want):
        x_want = np.array(x_want, dtype=float)
        index = np.clip(np.searchsorted(x, x_want, side="right") - 1, 0, len(x) - 2)
        v = (x_want - x[index])[:, None]
        return a[index] + b[index]*v + c[index]*v**2 + d[index]*v**3

    #returns that function
    return spline_function

def spline_multiple(x, y, z, new_x, new_y):
    #only creates an array if needed
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = np.asarray(z, float)

    #These are going to be the points at where new values will be recived through splining
    xf = np.linspace(x[0], x[-1], new_x)
    yf = np.linspace(y[0], y[-1], new_y)

    #in z, it is set up as y (rows) x (columns). This needs to be switched so we
    #transform it. Then it gos to the spline function
    cspx = natural_cubic_spline(x, z.T)
    # we have to get all the values for Z using the new x values.
    Zi = cspx(xf)

    #again the rows and columns are mized, so y (columns) x (rows). This needs to be flipped
    cspy = natural_cubic_spline(y, Zi.T)
    #we have to get all the values for Z using the new y values. The x values
    # were factored in in the previous steps
    Z = cspy(yf)

    #X repeats xf down every row, and Y repeats yf across every column,
    # so X[j, i] and Y[j, i] are the coordinates of Z[j, i]
    X, Y = np.meshgrid(xf, yf)
    return X, Y, Z

def show_spline(x, y, z, title="Cubic Spline Surface", xlabel="x", ylabel="y", zlabel="f(x, y)"):
    cmap = "terrain"
    start = 50
    min_points = 3
    max_points = 200
    
    # x, y, z = the ORIGINAL data (z is rows = y, columns = x). The spline is
    #computed in here, so the slider can change how many points it uses.
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = np.asarray(z, float)

    #meshgrid gives each original height in z its own (x, y) coordinate pair
    xm, ym = np.meshgrid(x, y)

    fig = plt.figure(figsize=(12, 6))
    #left = 3D surface, right contour map
    #adds acolor bar for adjutsing how fine the spline values come out
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(bottom=0.15)
    colorbar = {}
    #I want something to trun on and off the points
    show_points = {"on": True}

    def draw(n):
        #needs to be an interger
        n = int(n)
        #interpolate into n x n points
        X, Y, Z = spline_multiple(x, y, z, n, n)

        #3D surface on the left
        ax.clear()
        #makes sure that the 3D model doesnt make it acube that squishes everyhing
        xr, yr = x[-1] - x[0], y[-1] - y[0]
        ax.set_box_aspect((xr, yr, 0.35 * max(xr, yr)))
        ax.plot_surface(X, Y, Z, cmap=cmap, rcount=n, ccount=n)
        pts3d = ax.scatter(xm, ym, z, color="red", s=25)
        pts3d.set_visible(show_points["on"])
        ax.set_title(title)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_zlabel(zlabel)

        #contour top down map
        ax2.clear()
        fill = ax2.contourf(X, Y, Z, 20, cmap=cmap)
        pts2d = ax2.scatter(xm, ym, c="red", s=12)
        pts2d.set_visible(show_points["on"])
        ax2.set_title(title + " (contour map)")
        ax2.set_xlabel(xlabel); ax2.set_ylabel(ylabel)
        ax2.set_aspect("equal")
        if "bar" not in colorbar:
            colorbar["bar"] = fig.colorbar(fill, ax=ax2, label=zlabel)
        else:
            colorbar["bar"].update_normal(fill)

        fig.canvas.draw_idle()

    #slider that controls how many new points there are
    slider_ax = fig.add_axes([0.25, 0.04, 0.5, 0.03])
    slider = Slider(slider_ax, "Points", min_points, max_points, valinit=start, valstep=1)
    slider.on_changed(draw)

    #makes a checkbox to toggle the data points
    check_ax = fig.add_axes([0.02, 0.85, 0.12, 0.08])
    check = CheckButtons(check_ax, ["Input points"], [True])
    def toggle(label):
        #flips the dots between on and off, then calls the draw
        show_points["on"] = not show_points["on"]
        draw(slider.val)
    check.on_clicked(toggle)

    #keep slider and checker so graph doesn't throw the widget stuff away
    fig._slider = slider
    fig._check = check

    #initial draw and show
    draw(start)
    plt.show()

if __name__ == "__main__":
    #test points and such
    #rando points
    xi = np.linspace(-10, 10, 15)
    yi = np.linspace(-10, 10, 15)

    #maxes a meshgrid for the 
    xm, ym = np.meshgrid(xi, yi)
    r = np.sqrt(xm**2 + ym**2)
    zi = 2*np.sin(r) * np.exp(-r/72) * 3

    show_spline(xi, yi, zi, title="Cubic Spline Surface", zlabel="f(x, y)")