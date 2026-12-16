"""Deep ++ extensions for the Python DAL ecosystem.

The package owns the Python implementations consumed directly in Python and through
the sibling R package ``daltoolboxdp`` via ``reticulate``.
"""

from .adversarial import AutoencAdvE, AutoencAdvEd
from .autoencoder import AutoencDenoiseE, AutoencDenoiseEd, AutoencE, AutoencEd
from .clustering import SkcluSpectral
from .convolutional import AutoencConvE, AutoencConvEd
from .events import HanAutoencoder, HanTranAd, HcpWaypoint
from .preprocessing import SkfsKbest, SkfsModel, SkfsRfe, SkimpKnn
from .pca_autoencoder import AutoencPcaE, AutoencPcaEd
from .recurrent import AutoencLstmE, AutoencLstmEd
from .stacked import AutoencStackedE, AutoencStackedEd
from .supervised import SkclaGb, TorchClaMlp, TorchRegMlp, TorchTabFtTransformer, TorchTabResnet
from .timeseries import TorchTsMlp, TsConv1D, TsGru, TsLstm, TsNbeats, TsPatchTst, TsTcn
from .variational import AutoencVariationalE, AutoencVariationalEd

__all__ = [
    "AutoencAdvE",
    "AutoencAdvEd",
    "AutoencConvE",
    "AutoencConvEd",
    "AutoencDenoiseE",
    "AutoencDenoiseEd",
    "AutoencE",
    "AutoencEd",
    "AutoencLstmE",
    "AutoencLstmEd",
    "AutoencPcaE",
    "AutoencPcaEd",
    "AutoencStackedE",
    "AutoencStackedEd",
    "AutoencVariationalE",
    "AutoencVariationalEd",
    "HanAutoencoder",
    "HanTranAd",
    "HcpWaypoint",
    "SkclaGb",
    "SkcluSpectral",
    "SkfsKbest",
    "SkfsModel",
    "SkfsRfe",
    "SkimpKnn",
    "TorchClaMlp",
    "TorchRegMlp",
    "TorchTabFtTransformer",
    "TorchTabResnet",
    "TorchTsMlp",
    "TsConv1D",
    "TsGru",
    "TsLstm",
    "TsNbeats",
    "TsPatchTst",
    "TsTcn",
]
__version__ = "1.11.757"
