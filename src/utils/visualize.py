import matplotlib.pyplot as plt

def plot_error(errors, title):
    plt.figure(figsize=(8,4))
    plt.plot(errors, linewidth=2)
    plt.xlabel("Cycle")
    plt.ylabel("Reconstruction Error")
    plt.title(title)
    plt.grid(True)
    plt.show()
