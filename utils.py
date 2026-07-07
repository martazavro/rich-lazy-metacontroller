def load_plot_config(use_latex=False):
    import matplotlib
    import matplotlib.pyplot as plt
    if use_latex:
        matplotlib.rc('text', usetex=True)
    # Configure figure
#     matplotlib.rc('font', **{'family': 'Helvetica'})
    # matplotlib.rcParams['figure.dpi'] = 1000
    TICK_SIZE = 2


    SMALL_SIZE = 8
    MEDIUM_SIZE = 9
    BIGGER_SIZE = 12
    plt.rc('font', size=MEDIUM_SIZE)  # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=MEDIUM_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
    plt.rc('xtick', direction='out')
    plt.rc('ytick', direction='out')
    plt.rc('xtick', top=False)
    plt.rc('ytick', right=False)
    plt.rc('axes', labelpad=5)
    plt.rc('axes.spines', right=False)
    plt.rc('axes.spines', top=False)
    plt.rc('patch', facecolor='None')
    plt.rc('axes', facecolor='None')
    plt.rc('axes', linewidth=1)
    plt.rc('ytick.major', size=TICK_SIZE)
    plt.rc('xtick.major', width=1)
    plt.rc('xtick.major', size=TICK_SIZE)
    plt.rc('ytick.major', width=1)


class Options(object):

    def __str__(self):
        return str(self.__dict__)

    def print_all_shapes(self):
        for key, value in self.__dict__.items():
            try:
                print(f"{key}: {value.shape}")
            except:
                print(f"{key}: {type(value)}")