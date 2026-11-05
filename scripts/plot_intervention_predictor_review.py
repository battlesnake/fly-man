"""Plot the fresh predictor's saved review against existing native outcomes."""
from human_fly.intervention_predictor import ROOT
from scripts import plot_short_predictor_review as plot


if __name__=='__main__':
    plot.PREDICTOR=ROOT
    plot.NATIVE=ROOT/'native-review'
    plot.main()
