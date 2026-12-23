"""Optimization result plotting.
"""

import matplotlib.pyplot as plt

BV_TARGET = 18
VTH_TARGET = 1.5


def plot_2d_trajs(dataset, results, labels, arrow_interval=100):
    """Plot trajectories and scatter dataset.

    results: List of (traj_x, traj_y, losses)
    """
    def plot_fig(ind_x, ind_y, ax):
        # Plot dataset.
        xs = dataset.raw_data[:, ind_x]
        ys = dataset.raw_data[:, ind_y]
        ax.scatter(xs, ys, color="plum", alpha=0.7, label="TCAD dataset")

        # Plot each traj.
        for i in range(len(results)):
            traj_y = results[i][1].detach().cpu().numpy()
            xs = dataset.normed_to_raw(traj_y[:, ind_x][:, None], [ind_x])
            ys = dataset.normed_to_raw(traj_y[:, ind_y][:, None], [ind_y])

            linewidth = 3 if i == 0 else 2
            ax.plot(xs, ys, label=labels[i], linewidth=linewidth)

            # Plot direction arrows.
            j = arrow_interval // 2
            while j < len(xs) - 1:
                x1 = xs[j]
                x2 = xs[j + 1]
                y1 = ys[j]
                y2 = ys[j + 1]
                ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={
                    "arrowstyle": "-|>",
                    "color": f"C{i}",
                    "lw": 0,
                    "mutation_scale": 30,
                    "alpha": 0.8,
                })
                j += arrow_interval

    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)

    # BV-Rsp.
    plot_fig(-3, -4, ax1)

    x_min, x_max = ax1.get_xlim()
    ax1.axvspan(x_min, BV_TARGET, color="red", alpha=0.2, hatch="/")
    ax1.set_xlim(x_min, x_max)

    ax1.set_xlabel("BV (Volts)")
    ax1.set_ylabel("$R_{sp}$ (Ohms)")
    #ax1.legend()

    # Vth-Rsp
    plot_fig(-1, -4, ax2)

    x_min, x_max = ax2.get_xlim()
    ax2.axvspan(VTH_TARGET - 0.1, VTH_TARGET + 0.1, color="green", alpha=0.2)
    ax2.set_xlim(x_min, x_max)

    ax2.set_xlabel("$V_{th}$ (Volts)")
    ax2.legend()

    plt.tight_layout()
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.show()


def write_recipes(recipes, file):
    """Write generated recipes to CSV file.
    """
    with open(file, "w") as fp:
        fp.write("Lsti,tox,nwellD1,nwellD2,nwellD3,dose_energy1,dose_energy2,dose_energy3,aneal_temp,Lextra,high_k,Rsp,BV,Rout,vth\n")
        for x in recipes:
            x = x.detach().cpu().tolist()
            x = map(str, x)
            fp.write(",".join(x))
            fp.write("\n")
