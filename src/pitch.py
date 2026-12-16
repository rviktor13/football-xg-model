from matplotlib.patches import Arc, Rectangle

def draw_half_pitch(ax, color="#8b949e"):
    for x, y, w, h in [(0, 60, 80, 60), (18, 102, 44, 18), (30, 114, 20, 6), (36, 120, 8, 2)]:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=1.2, zorder=3))
    ax.add_patch(Arc((40, 108), 20, 20, theta1=217, theta2=323, color=color, lw=1.2, zorder=3))
    ax.add_patch(Arc((40, 60), 20, 20, theta1=0, theta2=180, color=color, lw=1.2, zorder=3))
    ax.set_xlim(-2, 82); ax.set_ylim(58, 123); ax.set_aspect("equal"); ax.axis("off")
