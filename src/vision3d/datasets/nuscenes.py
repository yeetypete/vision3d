"""`nuScenes <https://www.nuscenes.org/>`_ Dataset."""

import json
import os
import sys
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Self,
    TypedDict,
    overload,
    override,
)

if sys.version_info >= (3, 13):
    from typing import ReadOnly
else:
    from typing_extensions import ReadOnly

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset
from torchcodec.decoders import decode_image
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.tv_tensors._dataset_wrapper import parse_target_keys

from vision3d.datasets import FusionInputs, SampleTargets
from vision3d.ops import accumulate_sweeps
from vision3d.ops._rotation import (
    _quaternion_canonical,
    _quaternion_multiply,
    _quaternion_to_euler,
    _quaternion_to_rotation_matrix,
    _rotation_matrix_to_quaternion,
    _wrap_angle,
)
from vision3d.tensors import (
    BoundingBox3DFormat,
    BoundingBoxes3D,
    CameraExtrinsics,
    CameraImages,
    CameraIntrinsics,
    GridMask3D,
    PointCloud3D,
)
from vision3d.transforms.functional import filter_close_points_point_cloud

# Box formats that NuScenes3D can return.
_BOX_FORMATS = (
    BoundingBox3DFormat.XYZLWHY,
    BoundingBox3DFormat.XYZLWHYPR,
    BoundingBox3DFormat.XYZLWHQ,
)

# Detection class set used for evaluation, Mirrors
# ``nuscenes.eval.detection.constants.DETECTION_NAMES``.
_DETECTION_NAMES = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
)

# Mapping from the 23 fine-grained nuScenes category names to the 10
# detection classes. Mirrors
# ``nuscenes.eval.detection.utils.category_to_detection_name``.
_CATEGORY_TO_DETECTION = {
    "movable_object.barrier": "barrier",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}

# Subset of ``nuscenes.NuScenes.table_names`` from nuscenes-devkit
# required for 3D tasks.
_TABLE_NAMES = (
    "category",
    "instance",
    "sensor",
    "calibrated_sensor",
    "ego_pose",
    "log",
    "scene",
    "sample",
    "sample_data",
    "sample_annotation",
)

# Map expansion layers that can be rasterized. Mirrors
# ``NuScenesMap.non_geometric_polygon_layers`` and the line layers of
# ``NuScenesMap.non_geometric_line_layers``.
# ``traffic_light`` is left out because the nuscenes-devkit does not
# render a mask for it.
_MAP_POLYGON_LAYERS = (
    "drivable_area",
    "road_segment",
    "road_block",
    "lane",
    "ped_crossing",
    "walkway",
    "stop_line",
    "carpark_area",
)
_MAP_LINE_LAYERS = ("road_divider", "lane_divider")
# In the order of ``NuScenesMap.non_geometric_layers``.
_MAP_LAYERS = (*_MAP_POLYGON_LAYERS, *_MAP_LINE_LAYERS)
# singapore-hollandvillage and singapore-queenstown have no individual road
# blocks. Every ``road_block`` there shares one polygon that covers the whole
# drivable area. See https://github.com/nutonomy/nuscenes-devkit/issues/1183.
_MAP_DEFAULT_LAYERS = tuple(name for name in _MAP_LAYERS if name != "road_block")

# Colors of the map expansion layers. Mirrors
# ``NuScenesMapExplorer.color_map`` from nuscenes-devkit.
_MAP_LAYER_COLORS = {
    "drivable_area": "#a6cee3",
    "road_segment": "#1f78b4",
    "road_block": "#b2df8a",
    "lane": "#33a02c",
    "ped_crossing": "#fb9a99",
    "walkway": "#e31a1c",
    "stop_line": "#fdbf6f",
    "carpark_area": "#ff7f00",
    "road_divider": "#cab2d6",
    "lane_divider": "#6a3d9a",
}

# Width in cells of rasterized line layers. The nuscenes-devkit uses
# ``cv2.polylines`` with a thickness of 2 to draw lines 3 cells wide.
_MAP_LINE_WIDTH = 3


# Hard-coded scene splits from ``nuscenes.utils.splits``.
_TRAIN = (
    "scene-0001",
    "scene-0002",
    "scene-0004",
    "scene-0005",
    "scene-0006",
    "scene-0007",
    "scene-0008",
    "scene-0009",
    "scene-0010",
    "scene-0011",
    "scene-0019",
    "scene-0020",
    "scene-0021",
    "scene-0022",
    "scene-0023",
    "scene-0024",
    "scene-0025",
    "scene-0026",
    "scene-0027",
    "scene-0028",
    "scene-0029",
    "scene-0030",
    "scene-0031",
    "scene-0032",
    "scene-0033",
    "scene-0034",
    "scene-0041",
    "scene-0042",
    "scene-0043",
    "scene-0044",
    "scene-0045",
    "scene-0046",
    "scene-0047",
    "scene-0048",
    "scene-0049",
    "scene-0050",
    "scene-0051",
    "scene-0052",
    "scene-0053",
    "scene-0054",
    "scene-0055",
    "scene-0056",
    "scene-0057",
    "scene-0058",
    "scene-0059",
    "scene-0060",
    "scene-0061",
    "scene-0062",
    "scene-0063",
    "scene-0064",
    "scene-0065",
    "scene-0066",
    "scene-0067",
    "scene-0068",
    "scene-0069",
    "scene-0070",
    "scene-0071",
    "scene-0072",
    "scene-0073",
    "scene-0074",
    "scene-0075",
    "scene-0076",
    "scene-0120",
    "scene-0121",
    "scene-0122",
    "scene-0123",
    "scene-0124",
    "scene-0125",
    "scene-0126",
    "scene-0127",
    "scene-0128",
    "scene-0129",
    "scene-0130",
    "scene-0131",
    "scene-0132",
    "scene-0133",
    "scene-0134",
    "scene-0135",
    "scene-0138",
    "scene-0139",
    "scene-0149",
    "scene-0150",
    "scene-0151",
    "scene-0152",
    "scene-0154",
    "scene-0155",
    "scene-0157",
    "scene-0158",
    "scene-0159",
    "scene-0160",
    "scene-0161",
    "scene-0162",
    "scene-0163",
    "scene-0164",
    "scene-0165",
    "scene-0166",
    "scene-0167",
    "scene-0168",
    "scene-0170",
    "scene-0171",
    "scene-0172",
    "scene-0173",
    "scene-0174",
    "scene-0175",
    "scene-0176",
    "scene-0177",
    "scene-0178",
    "scene-0179",
    "scene-0180",
    "scene-0181",
    "scene-0182",
    "scene-0183",
    "scene-0184",
    "scene-0185",
    "scene-0187",
    "scene-0188",
    "scene-0190",
    "scene-0191",
    "scene-0192",
    "scene-0193",
    "scene-0194",
    "scene-0195",
    "scene-0196",
    "scene-0199",
    "scene-0200",
    "scene-0202",
    "scene-0203",
    "scene-0204",
    "scene-0206",
    "scene-0207",
    "scene-0208",
    "scene-0209",
    "scene-0210",
    "scene-0211",
    "scene-0212",
    "scene-0213",
    "scene-0214",
    "scene-0218",
    "scene-0219",
    "scene-0220",
    "scene-0222",
    "scene-0224",
    "scene-0225",
    "scene-0226",
    "scene-0227",
    "scene-0228",
    "scene-0229",
    "scene-0230",
    "scene-0231",
    "scene-0232",
    "scene-0233",
    "scene-0234",
    "scene-0235",
    "scene-0236",
    "scene-0237",
    "scene-0238",
    "scene-0239",
    "scene-0240",
    "scene-0241",
    "scene-0242",
    "scene-0243",
    "scene-0244",
    "scene-0245",
    "scene-0246",
    "scene-0247",
    "scene-0248",
    "scene-0249",
    "scene-0250",
    "scene-0251",
    "scene-0252",
    "scene-0253",
    "scene-0254",
    "scene-0255",
    "scene-0256",
    "scene-0257",
    "scene-0258",
    "scene-0259",
    "scene-0260",
    "scene-0261",
    "scene-0262",
    "scene-0263",
    "scene-0264",
    "scene-0283",
    "scene-0284",
    "scene-0285",
    "scene-0286",
    "scene-0287",
    "scene-0288",
    "scene-0289",
    "scene-0290",
    "scene-0291",
    "scene-0292",
    "scene-0293",
    "scene-0294",
    "scene-0295",
    "scene-0296",
    "scene-0297",
    "scene-0298",
    "scene-0299",
    "scene-0300",
    "scene-0301",
    "scene-0302",
    "scene-0303",
    "scene-0304",
    "scene-0305",
    "scene-0306",
    "scene-0315",
    "scene-0316",
    "scene-0317",
    "scene-0318",
    "scene-0321",
    "scene-0323",
    "scene-0324",
    "scene-0328",
    "scene-0347",
    "scene-0348",
    "scene-0349",
    "scene-0350",
    "scene-0351",
    "scene-0352",
    "scene-0353",
    "scene-0354",
    "scene-0355",
    "scene-0356",
    "scene-0357",
    "scene-0358",
    "scene-0359",
    "scene-0360",
    "scene-0361",
    "scene-0362",
    "scene-0363",
    "scene-0364",
    "scene-0365",
    "scene-0366",
    "scene-0367",
    "scene-0368",
    "scene-0369",
    "scene-0370",
    "scene-0371",
    "scene-0372",
    "scene-0373",
    "scene-0374",
    "scene-0375",
    "scene-0376",
    "scene-0377",
    "scene-0378",
    "scene-0379",
    "scene-0380",
    "scene-0381",
    "scene-0382",
    "scene-0383",
    "scene-0384",
    "scene-0385",
    "scene-0386",
    "scene-0388",
    "scene-0389",
    "scene-0390",
    "scene-0391",
    "scene-0392",
    "scene-0393",
    "scene-0394",
    "scene-0395",
    "scene-0396",
    "scene-0397",
    "scene-0398",
    "scene-0399",
    "scene-0400",
    "scene-0401",
    "scene-0402",
    "scene-0403",
    "scene-0405",
    "scene-0406",
    "scene-0407",
    "scene-0408",
    "scene-0410",
    "scene-0411",
    "scene-0412",
    "scene-0413",
    "scene-0414",
    "scene-0415",
    "scene-0416",
    "scene-0417",
    "scene-0418",
    "scene-0419",
    "scene-0420",
    "scene-0421",
    "scene-0422",
    "scene-0423",
    "scene-0424",
    "scene-0425",
    "scene-0426",
    "scene-0427",
    "scene-0428",
    "scene-0429",
    "scene-0430",
    "scene-0431",
    "scene-0432",
    "scene-0433",
    "scene-0434",
    "scene-0435",
    "scene-0436",
    "scene-0437",
    "scene-0438",
    "scene-0439",
    "scene-0440",
    "scene-0441",
    "scene-0442",
    "scene-0443",
    "scene-0444",
    "scene-0445",
    "scene-0446",
    "scene-0447",
    "scene-0448",
    "scene-0449",
    "scene-0450",
    "scene-0451",
    "scene-0452",
    "scene-0453",
    "scene-0454",
    "scene-0455",
    "scene-0456",
    "scene-0457",
    "scene-0458",
    "scene-0459",
    "scene-0461",
    "scene-0462",
    "scene-0463",
    "scene-0464",
    "scene-0465",
    "scene-0467",
    "scene-0468",
    "scene-0469",
    "scene-0471",
    "scene-0472",
    "scene-0474",
    "scene-0475",
    "scene-0476",
    "scene-0477",
    "scene-0478",
    "scene-0479",
    "scene-0480",
    "scene-0499",
    "scene-0500",
    "scene-0501",
    "scene-0502",
    "scene-0504",
    "scene-0505",
    "scene-0506",
    "scene-0507",
    "scene-0508",
    "scene-0509",
    "scene-0510",
    "scene-0511",
    "scene-0512",
    "scene-0513",
    "scene-0514",
    "scene-0515",
    "scene-0517",
    "scene-0518",
    "scene-0525",
    "scene-0526",
    "scene-0527",
    "scene-0528",
    "scene-0529",
    "scene-0530",
    "scene-0531",
    "scene-0532",
    "scene-0533",
    "scene-0534",
    "scene-0535",
    "scene-0536",
    "scene-0537",
    "scene-0538",
    "scene-0539",
    "scene-0541",
    "scene-0542",
    "scene-0543",
    "scene-0544",
    "scene-0545",
    "scene-0546",
    "scene-0566",
    "scene-0568",
    "scene-0570",
    "scene-0571",
    "scene-0572",
    "scene-0573",
    "scene-0574",
    "scene-0575",
    "scene-0576",
    "scene-0577",
    "scene-0578",
    "scene-0580",
    "scene-0582",
    "scene-0583",
    "scene-0584",
    "scene-0585",
    "scene-0586",
    "scene-0587",
    "scene-0588",
    "scene-0589",
    "scene-0590",
    "scene-0591",
    "scene-0592",
    "scene-0593",
    "scene-0594",
    "scene-0595",
    "scene-0596",
    "scene-0597",
    "scene-0598",
    "scene-0599",
    "scene-0600",
    "scene-0639",
    "scene-0640",
    "scene-0641",
    "scene-0642",
    "scene-0643",
    "scene-0644",
    "scene-0645",
    "scene-0646",
    "scene-0647",
    "scene-0648",
    "scene-0649",
    "scene-0650",
    "scene-0651",
    "scene-0652",
    "scene-0653",
    "scene-0654",
    "scene-0655",
    "scene-0656",
    "scene-0657",
    "scene-0658",
    "scene-0659",
    "scene-0660",
    "scene-0661",
    "scene-0662",
    "scene-0663",
    "scene-0664",
    "scene-0665",
    "scene-0666",
    "scene-0667",
    "scene-0668",
    "scene-0669",
    "scene-0670",
    "scene-0671",
    "scene-0672",
    "scene-0673",
    "scene-0674",
    "scene-0675",
    "scene-0676",
    "scene-0677",
    "scene-0678",
    "scene-0679",
    "scene-0681",
    "scene-0683",
    "scene-0684",
    "scene-0685",
    "scene-0686",
    "scene-0687",
    "scene-0688",
    "scene-0689",
    "scene-0695",
    "scene-0696",
    "scene-0697",
    "scene-0698",
    "scene-0700",
    "scene-0701",
    "scene-0703",
    "scene-0704",
    "scene-0705",
    "scene-0706",
    "scene-0707",
    "scene-0708",
    "scene-0709",
    "scene-0710",
    "scene-0711",
    "scene-0712",
    "scene-0713",
    "scene-0714",
    "scene-0715",
    "scene-0716",
    "scene-0717",
    "scene-0718",
    "scene-0719",
    "scene-0726",
    "scene-0727",
    "scene-0728",
    "scene-0730",
    "scene-0731",
    "scene-0733",
    "scene-0734",
    "scene-0735",
    "scene-0736",
    "scene-0737",
    "scene-0738",
    "scene-0739",
    "scene-0740",
    "scene-0741",
    "scene-0744",
    "scene-0746",
    "scene-0747",
    "scene-0749",
    "scene-0750",
    "scene-0751",
    "scene-0752",
    "scene-0757",
    "scene-0758",
    "scene-0759",
    "scene-0760",
    "scene-0761",
    "scene-0762",
    "scene-0763",
    "scene-0764",
    "scene-0765",
    "scene-0767",
    "scene-0768",
    "scene-0769",
    "scene-0786",
    "scene-0787",
    "scene-0789",
    "scene-0790",
    "scene-0791",
    "scene-0792",
    "scene-0803",
    "scene-0804",
    "scene-0805",
    "scene-0806",
    "scene-0808",
    "scene-0809",
    "scene-0810",
    "scene-0811",
    "scene-0812",
    "scene-0813",
    "scene-0815",
    "scene-0816",
    "scene-0817",
    "scene-0819",
    "scene-0820",
    "scene-0821",
    "scene-0822",
    "scene-0847",
    "scene-0848",
    "scene-0849",
    "scene-0850",
    "scene-0851",
    "scene-0852",
    "scene-0853",
    "scene-0854",
    "scene-0855",
    "scene-0856",
    "scene-0858",
    "scene-0860",
    "scene-0861",
    "scene-0862",
    "scene-0863",
    "scene-0864",
    "scene-0865",
    "scene-0866",
    "scene-0868",
    "scene-0869",
    "scene-0870",
    "scene-0871",
    "scene-0872",
    "scene-0873",
    "scene-0875",
    "scene-0876",
    "scene-0877",
    "scene-0878",
    "scene-0880",
    "scene-0882",
    "scene-0883",
    "scene-0884",
    "scene-0885",
    "scene-0886",
    "scene-0887",
    "scene-0888",
    "scene-0889",
    "scene-0890",
    "scene-0891",
    "scene-0892",
    "scene-0893",
    "scene-0894",
    "scene-0895",
    "scene-0896",
    "scene-0897",
    "scene-0898",
    "scene-0899",
    "scene-0900",
    "scene-0901",
    "scene-0902",
    "scene-0903",
    "scene-0945",
    "scene-0947",
    "scene-0949",
    "scene-0952",
    "scene-0953",
    "scene-0955",
    "scene-0956",
    "scene-0957",
    "scene-0958",
    "scene-0959",
    "scene-0960",
    "scene-0961",
    "scene-0975",
    "scene-0976",
    "scene-0977",
    "scene-0978",
    "scene-0979",
    "scene-0980",
    "scene-0981",
    "scene-0982",
    "scene-0983",
    "scene-0984",
    "scene-0988",
    "scene-0989",
    "scene-0990",
    "scene-0991",
    "scene-0992",
    "scene-0994",
    "scene-0995",
    "scene-0996",
    "scene-0997",
    "scene-0998",
    "scene-0999",
    "scene-1000",
    "scene-1001",
    "scene-1002",
    "scene-1003",
    "scene-1004",
    "scene-1005",
    "scene-1006",
    "scene-1007",
    "scene-1008",
    "scene-1009",
    "scene-1010",
    "scene-1011",
    "scene-1012",
    "scene-1013",
    "scene-1014",
    "scene-1015",
    "scene-1016",
    "scene-1017",
    "scene-1018",
    "scene-1019",
    "scene-1020",
    "scene-1021",
    "scene-1022",
    "scene-1023",
    "scene-1024",
    "scene-1025",
    "scene-1044",
    "scene-1045",
    "scene-1046",
    "scene-1047",
    "scene-1048",
    "scene-1049",
    "scene-1050",
    "scene-1051",
    "scene-1052",
    "scene-1053",
    "scene-1054",
    "scene-1055",
    "scene-1056",
    "scene-1057",
    "scene-1058",
    "scene-1074",
    "scene-1075",
    "scene-1076",
    "scene-1077",
    "scene-1078",
    "scene-1079",
    "scene-1080",
    "scene-1081",
    "scene-1082",
    "scene-1083",
    "scene-1084",
    "scene-1085",
    "scene-1086",
    "scene-1087",
    "scene-1088",
    "scene-1089",
    "scene-1090",
    "scene-1091",
    "scene-1092",
    "scene-1093",
    "scene-1094",
    "scene-1095",
    "scene-1096",
    "scene-1097",
    "scene-1098",
    "scene-1099",
    "scene-1100",
    "scene-1101",
    "scene-1102",
    "scene-1104",
    "scene-1105",
    "scene-1106",
    "scene-1107",
    "scene-1108",
    "scene-1109",
    "scene-1110",
)

_VAL = (
    "scene-0003",
    "scene-0012",
    "scene-0013",
    "scene-0014",
    "scene-0015",
    "scene-0016",
    "scene-0017",
    "scene-0018",
    "scene-0035",
    "scene-0036",
    "scene-0038",
    "scene-0039",
    "scene-0092",
    "scene-0093",
    "scene-0094",
    "scene-0095",
    "scene-0096",
    "scene-0097",
    "scene-0098",
    "scene-0099",
    "scene-0100",
    "scene-0101",
    "scene-0102",
    "scene-0103",
    "scene-0104",
    "scene-0105",
    "scene-0106",
    "scene-0107",
    "scene-0108",
    "scene-0109",
    "scene-0110",
    "scene-0221",
    "scene-0268",
    "scene-0269",
    "scene-0270",
    "scene-0271",
    "scene-0272",
    "scene-0273",
    "scene-0274",
    "scene-0275",
    "scene-0276",
    "scene-0277",
    "scene-0278",
    "scene-0329",
    "scene-0330",
    "scene-0331",
    "scene-0332",
    "scene-0344",
    "scene-0345",
    "scene-0346",
    "scene-0519",
    "scene-0520",
    "scene-0521",
    "scene-0522",
    "scene-0523",
    "scene-0524",
    "scene-0552",
    "scene-0553",
    "scene-0554",
    "scene-0555",
    "scene-0556",
    "scene-0557",
    "scene-0558",
    "scene-0559",
    "scene-0560",
    "scene-0561",
    "scene-0562",
    "scene-0563",
    "scene-0564",
    "scene-0565",
    "scene-0625",
    "scene-0626",
    "scene-0627",
    "scene-0629",
    "scene-0630",
    "scene-0632",
    "scene-0633",
    "scene-0634",
    "scene-0635",
    "scene-0636",
    "scene-0637",
    "scene-0638",
    "scene-0770",
    "scene-0771",
    "scene-0775",
    "scene-0777",
    "scene-0778",
    "scene-0780",
    "scene-0781",
    "scene-0782",
    "scene-0783",
    "scene-0784",
    "scene-0794",
    "scene-0795",
    "scene-0796",
    "scene-0797",
    "scene-0798",
    "scene-0799",
    "scene-0800",
    "scene-0802",
    "scene-0904",
    "scene-0905",
    "scene-0906",
    "scene-0907",
    "scene-0908",
    "scene-0909",
    "scene-0910",
    "scene-0911",
    "scene-0912",
    "scene-0913",
    "scene-0914",
    "scene-0915",
    "scene-0916",
    "scene-0917",
    "scene-0919",
    "scene-0920",
    "scene-0921",
    "scene-0922",
    "scene-0923",
    "scene-0924",
    "scene-0925",
    "scene-0926",
    "scene-0927",
    "scene-0928",
    "scene-0929",
    "scene-0930",
    "scene-0931",
    "scene-0962",
    "scene-0963",
    "scene-0966",
    "scene-0967",
    "scene-0968",
    "scene-0969",
    "scene-0971",
    "scene-0972",
    "scene-1059",
    "scene-1060",
    "scene-1061",
    "scene-1062",
    "scene-1063",
    "scene-1064",
    "scene-1065",
    "scene-1066",
    "scene-1067",
    "scene-1068",
    "scene-1069",
    "scene-1070",
    "scene-1071",
    "scene-1072",
    "scene-1073",
)

_TEST = (
    "scene-0077",
    "scene-0078",
    "scene-0079",
    "scene-0080",
    "scene-0081",
    "scene-0082",
    "scene-0083",
    "scene-0084",
    "scene-0085",
    "scene-0086",
    "scene-0087",
    "scene-0088",
    "scene-0089",
    "scene-0090",
    "scene-0091",
    "scene-0111",
    "scene-0112",
    "scene-0113",
    "scene-0114",
    "scene-0115",
    "scene-0116",
    "scene-0117",
    "scene-0118",
    "scene-0119",
    "scene-0140",
    "scene-0142",
    "scene-0143",
    "scene-0144",
    "scene-0145",
    "scene-0146",
    "scene-0147",
    "scene-0148",
    "scene-0265",
    "scene-0266",
    "scene-0279",
    "scene-0280",
    "scene-0281",
    "scene-0282",
    "scene-0307",
    "scene-0308",
    "scene-0309",
    "scene-0310",
    "scene-0311",
    "scene-0312",
    "scene-0313",
    "scene-0314",
    "scene-0333",
    "scene-0334",
    "scene-0335",
    "scene-0336",
    "scene-0337",
    "scene-0338",
    "scene-0339",
    "scene-0340",
    "scene-0341",
    "scene-0342",
    "scene-0343",
    "scene-0481",
    "scene-0482",
    "scene-0483",
    "scene-0484",
    "scene-0485",
    "scene-0486",
    "scene-0487",
    "scene-0488",
    "scene-0489",
    "scene-0490",
    "scene-0491",
    "scene-0492",
    "scene-0493",
    "scene-0494",
    "scene-0495",
    "scene-0496",
    "scene-0497",
    "scene-0498",
    "scene-0547",
    "scene-0548",
    "scene-0549",
    "scene-0550",
    "scene-0551",
    "scene-0601",
    "scene-0602",
    "scene-0603",
    "scene-0604",
    "scene-0606",
    "scene-0607",
    "scene-0608",
    "scene-0609",
    "scene-0610",
    "scene-0611",
    "scene-0612",
    "scene-0613",
    "scene-0614",
    "scene-0615",
    "scene-0616",
    "scene-0617",
    "scene-0618",
    "scene-0619",
    "scene-0620",
    "scene-0621",
    "scene-0622",
    "scene-0623",
    "scene-0624",
    "scene-0827",
    "scene-0828",
    "scene-0829",
    "scene-0830",
    "scene-0831",
    "scene-0833",
    "scene-0834",
    "scene-0835",
    "scene-0836",
    "scene-0837",
    "scene-0838",
    "scene-0839",
    "scene-0840",
    "scene-0841",
    "scene-0842",
    "scene-0844",
    "scene-0845",
    "scene-0846",
    "scene-0932",
    "scene-0933",
    "scene-0935",
    "scene-0936",
    "scene-0937",
    "scene-0938",
    "scene-0939",
    "scene-0940",
    "scene-0941",
    "scene-0942",
    "scene-0943",
    "scene-1026",
    "scene-1027",
    "scene-1028",
    "scene-1029",
    "scene-1030",
    "scene-1031",
    "scene-1032",
    "scene-1033",
    "scene-1034",
    "scene-1035",
    "scene-1036",
    "scene-1037",
    "scene-1038",
    "scene-1039",
    "scene-1040",
    "scene-1041",
    "scene-1042",
    "scene-1043",
)

_MINI_TRAIN = (
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)

_MINI_VAL = ("scene-0103", "scene-0916")

_VERSION_SPLITS = {
    "v1.0-mini": {"train": _MINI_TRAIN, "val": _MINI_VAL},
    "v1.0-trainval": {"train": _TRAIN, "val": _VAL},
    "v1.0-test": {"test": _TEST},
}


class _Category(TypedDict):
    token: ReadOnly[str]
    name: ReadOnly[str]
    description: ReadOnly[str]


class _Instance(TypedDict):
    token: ReadOnly[str]
    category_token: ReadOnly[str]
    nbr_annotations: ReadOnly[int]
    first_annotation_token: ReadOnly[str]
    last_annotation_token: ReadOnly[str]


class _Sensor(TypedDict):
    token: ReadOnly[str]
    channel: ReadOnly[str]
    modality: ReadOnly[str]


class _CalibratedSensor(TypedDict):
    token: ReadOnly[str]
    sensor_token: ReadOnly[str]
    translation: ReadOnly[list[float]]
    rotation: ReadOnly[list[float]]
    # ``camera_intrinsic`` is a 3x3 matrix for cameras and an empty list for
    # other modalities (lidar, radar).
    camera_intrinsic: ReadOnly[list[list[float]]]


class _EgoPose(TypedDict):
    token: ReadOnly[str]
    timestamp: ReadOnly[int]
    rotation: ReadOnly[list[float]]
    translation: ReadOnly[list[float]]


class _Log(TypedDict):
    token: ReadOnly[str]
    logfile: ReadOnly[str]
    vehicle: ReadOnly[str]
    date_captured: ReadOnly[str]
    location: ReadOnly[str]


class _Scene(TypedDict):
    token: ReadOnly[str]
    log_token: ReadOnly[str]
    nbr_samples: ReadOnly[int]
    first_sample_token: ReadOnly[str]
    last_sample_token: ReadOnly[str]
    name: ReadOnly[str]
    description: ReadOnly[str]


class _Sample(TypedDict):
    token: ReadOnly[str]
    timestamp: ReadOnly[int]
    prev: ReadOnly[str]
    next: ReadOnly[str]
    scene_token: ReadOnly[str]
    # ``data`` and ``anns`` are populated by ``_NuScenesDB.__init__`` and
    # remain writable so the parser can assign and mutate them.
    data: dict[str, str]
    anns: list[str]


class _SampleData(TypedDict):
    token: ReadOnly[str]
    sample_token: ReadOnly[str]
    ego_pose_token: ReadOnly[str]
    calibrated_sensor_token: ReadOnly[str]
    timestamp: ReadOnly[int]
    fileformat: ReadOnly[str]
    is_key_frame: ReadOnly[bool]
    height: ReadOnly[int]
    width: ReadOnly[int]
    filename: ReadOnly[str]
    prev: ReadOnly[str]
    next: ReadOnly[str]
    # ``channel``/``sensor_modality`` are populated by ``_NuScenesDB.__init__``.
    channel: str
    sensor_modality: str


class _SampleAnnotation(TypedDict):
    token: ReadOnly[str]
    sample_token: ReadOnly[str]
    instance_token: ReadOnly[str]
    visibility_token: ReadOnly[str]
    attribute_tokens: ReadOnly[list[str]]
    translation: ReadOnly[list[float]]
    size: ReadOnly[list[float]]
    rotation: ReadOnly[list[float]]
    prev: ReadOnly[str]
    next: ReadOnly[str]
    num_lidar_pts: ReadOnly[int]
    num_radar_pts: ReadOnly[int]
    # ``category_name`` is populated by ``_NuScenesDB.__init__``.
    category_name: str


class _NuScenesDB:
    """Minimal JSON-table parser for nuScenes.

    Replaces ``nuscenes.nuscenes.NuScenes`` from the nuscenes-devkit. Loads
    the tables required for 3D object detection and builds the same reverse
    indexes and decorations as the devkit:

    - ``sample[i]["data"]``: ``{channel -> sample_data token}`` (key-frames
      only).
    - ``sample[i]["anns"]``: list of annotation tokens belonging to the
      sample.
    - ``sample_annotation[i]["category_name"]``: fine-grained category
      string, joined through ``instance -> category``.
    - ``sample_data[i]["channel"]`` / ``["sensor_modality"]``: joined through
      ``calibrated_sensor -> sensor``.

    Records are returned by reference.
    """

    def __init__(self, dataroot: str | os.PathLike[str], version: str) -> None:
        self.dataroot = Path(dataroot)
        self.version = version
        table_root = self.dataroot / version
        if not table_root.is_dir():
            msg = f"nuScenes tables not found at {str(table_root)!r}."
            raise FileNotFoundError(msg)

        def _load(name: str) -> Any:
            with (table_root / f"{name}.json").open() as f:
                return json.load(f)

        self.category: list[_Category] = _load("category")
        self.instance: list[_Instance] = _load("instance")
        self.sensor: list[_Sensor] = _load("sensor")
        self.calibrated_sensor: list[_CalibratedSensor] = _load("calibrated_sensor")
        self.ego_pose: list[_EgoPose] = _load("ego_pose")
        self.log: list[_Log] = _load("log")
        self.scene: list[_Scene] = _load("scene")
        self.sample: list[_Sample] = _load("sample")
        self.sample_data: list[_SampleData] = _load("sample_data")
        self.sample_annotation: list[_SampleAnnotation] = _load("sample_annotation")

        # Token -> table index, per table.
        self._token2ind: dict[str, dict[str, int]] = {
            name: {rec["token"]: i for i, rec in enumerate(getattr(self, name))}
            for name in _TABLE_NAMES
        }

        # Decorate sample_annotation with `category_name`.
        for ann in self.sample_annotation:
            inst = self.get("instance", ann["instance_token"])
            ann["category_name"] = self.get("category", inst["category_token"])["name"]

        # Build per-sample shortcuts: keyframe sensor data and annotation tokens.
        for sample in self.sample:
            sample["data"] = dict[str, str]()
            sample["anns"] = list[str]()
        # Decorate every sample_data with `channel`/`sensor_modality`.
        for sd in self.sample_data:
            cs = self.get("calibrated_sensor", sd["calibrated_sensor_token"])
            sensor = self.get("sensor", cs["sensor_token"])
            channel = sensor["channel"]
            sd["channel"] = channel
            sd["sensor_modality"] = sensor["modality"]
            if sd["is_key_frame"]:
                self.get("sample", sd["sample_token"])["data"][channel] = sd["token"]
        for ann in self.sample_annotation:
            self.get("sample", ann["sample_token"])["anns"].append(ann["token"])

    @overload
    def get(self, table_name: Literal["category"], token: str) -> _Category: ...
    @overload
    def get(self, table_name: Literal["instance"], token: str) -> _Instance: ...
    @overload
    def get(self, table_name: Literal["sensor"], token: str) -> _Sensor: ...
    @overload
    def get(
        self, table_name: Literal["calibrated_sensor"], token: str
    ) -> _CalibratedSensor: ...
    @overload
    def get(self, table_name: Literal["ego_pose"], token: str) -> _EgoPose: ...
    @overload
    def get(self, table_name: Literal["log"], token: str) -> _Log: ...
    @overload
    def get(self, table_name: Literal["scene"], token: str) -> _Scene: ...
    @overload
    def get(self, table_name: Literal["sample"], token: str) -> _Sample: ...
    @overload
    def get(self, table_name: Literal["sample_data"], token: str) -> _SampleData: ...
    @overload
    def get(
        self, table_name: Literal["sample_annotation"], token: str
    ) -> _SampleAnnotation: ...
    def get(self, table_name: str, token: str) -> Any:
        """Return the record with the given token from ``table_name``."""
        return getattr(self, table_name)[self._token2ind[table_name][token]]


class _MapGeometry(NamedTuple):
    """One polygon or line of a map expansion layer.

    Attributes:
        points: ``[N, 2]`` global ``(x, y)`` vertices of a polygon's outline
            or of a line.
        holes: ``[M, 2]`` vertices of each hole of a polygon. Lines have
            none.
    """

    points: np.ndarray
    holes: list[np.ndarray]


class _MapNodes:
    """Global ``(x, y)`` coordinates of map expansion ``node`` records.

    Indexing with a list of node tokens returns their ``[N, 2]`` coordinates
    in the same order.
    """

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._index = {record["token"]: i for i, record in enumerate(records)}
        self._xy = np.array(
            [(record["x"], record["y"]) for record in records], dtype=np.float64
        ).reshape(-1, 2)

    def __getitem__(self, tokens: list[str]) -> np.ndarray:
        return self._xy[[self._index[t] for t in tokens]]


@dataclass(frozen=True)
class _MapLayer:
    """Geometries of one map expansion layer.

    Attributes:
        geoms: The layer's polygons or lines.
        bounds: ``[N, 4]`` global ``(x_min, y_min, x_max, y_max)`` of each
            geometry.
        polygonal: Whether ``geoms`` are polygons rather than lines.
    """

    geoms: list[_MapGeometry]
    bounds: np.ndarray
    polygonal: bool

    @classmethod
    def from_geoms(cls, geoms: list[_MapGeometry], polygonal: bool) -> Self:
        """Create a layer from its geometries.

        Returns:
            The layer with the bounding box of each geometry.
        """
        bounds = [(*g.points.min(axis=0), *g.points.max(axis=0)) for g in geoms]
        return cls(geoms, np.array(bounds, dtype=np.float64).reshape(-1, 4), polygonal)

    def in_patch(self, patch: np.ndarray) -> list[_MapGeometry]:
        """Select the geometries whose bounding box overlaps a patch.

        Args:
            patch: Global ``(x_min, y_min, x_max, y_max)`` of the patch.

        Returns:
            The overlapping geometries.
        """
        bounds = self.bounds
        overlapping = np.flatnonzero(
            (bounds[:, 0] <= patch[2])
            & (bounds[:, 2] >= patch[0])
            & (bounds[:, 1] <= patch[3])
            & (bounds[:, 3] >= patch[1])
        )
        return [self.geoms[i] for i in overlapping]


class _NuScenesMap:
    """Rasterizer for one map location of the nuScenes map expansion.

    Loads one ``maps/expansion/<location>.json`` file, e.g.
    ``boston-seaport.json``, which covers every scene recorded at that
    location. :meth:`rasterize` draws one layer into a grid placed anywhere
    on the map. :class:`NuScenes3D` calls it for every sample with the patch
    around the sample's lidar. This is a reimplementation of
    ``nuscenes.map_expansion.map_api.NuScenesMap.get_map_mask`` without
    opencv or shapely.
    """

    def __init__(self, path: Path, layer_names: Iterable[str]) -> None:
        with path.open() as f:
            expansion = json.load(f)
        version = expansion.get("version")
        if version is None or tuple(map(int, version.split("."))) < (1, 3):
            msg = (
                f"nuScenes map expansion at {str(path)!r} has version "
                f"{version}. Version 1.3 or newer is required."
            )
            raise ValueError(msg)

        nodes = _MapNodes(expansion["node"])
        polygons = {rec["token"]: rec for rec in expansion["polygon"]}
        lines = {rec["token"]: rec for rec in expansion["line"]}

        self._layers: dict[str, _MapLayer] = {}
        for name in layer_names:
            geoms = _layer_geometries(expansion[name], polygons, lines, nodes)
            self._layers[name] = _MapLayer.from_geoms(
                geoms, name in _MAP_POLYGON_LAYERS
            )

    def rasterize(
        self,
        name: str,
        global_to_cell: np.ndarray,
        size: tuple[int, int],
        bounds: np.ndarray,
    ) -> np.ndarray:
        """Rasterize one layer into a grid.

        Vertices are rounded to the nearest cell center before drawing. A
        line covers a stroke ``_MAP_LINE_WIDTH`` cells wide.

        Args:
            name: Layer name.
            global_to_cell: ``[2, 3]`` affine transform from global ``(x, y)``
                to cell coordinates ``(column, row)``, where integers are cell
                centers.
            size: Grid size ``(H, W)``.
            bounds: Global ``(x_min, y_min, x_max, y_max)`` that encloses the
                grid. Geometries outside it are skipped.

        Returns:
            ``[H, W]`` boolean mask.
        """
        height, width = size
        layer = self._layers[name]
        image = Image.new("L", (width, height))
        draw = ImageDraw.Draw(image)
        for geom in layer.in_patch(bounds):
            if not layer.polygonal:
                draw.line(
                    _to_cells(geom.points, global_to_cell),
                    fill=1,
                    width=_MAP_LINE_WIDTH,
                )
                continue
            # Note: the nuscenes-devkit incorrectly draws all polygons on one
            # canvas, where a hole also erases any polygon drawn earlier inside
            # it, e.g. drivable area islands. See
            # https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/map_expansion/map_api.py#L1879-L1890
            # We draw each polygon on its own canvas so its holes cannot erase
            # other polygons.
            canvas = Image.new("L", (width, height))
            canvas_draw = ImageDraw.Draw(canvas)
            canvas_draw.polygon(_to_cells(geom.points, global_to_cell), fill=255)
            for hole in geom.holes:
                canvas_draw.polygon(_to_cells(hole, global_to_cell), fill=0)
            image.paste(1, mask=canvas)
        return np.asarray(image, dtype=bool)


class NuScenes3D(Dataset[tuple[FusionInputs, SampleTargets]]):
    """`nuScenes <https://www.nuscenes.org/>`_ 3D object detection dataset.

    Returns samples in the **lidar frame** with annotations as
    :class:`~vision3d.tensors.BoundingBoxes3D` in ``box_format``.
    Multi-camera images, intrinsics, and lidar-to-camera extrinsics are
    returned for all 6 cameras.

    With ``"map"`` in ``target_keys``, each sample also carries a top-down map
    patch from the `nuScenes map expansion
    <https://www.nuscenes.org/download>`_ as a
    :class:`~vision3d.tensors.GridMask3D` with one boolean channel per entry
    of ``map_layers``. The expansion is a separate archive that
    ``download=True`` fetches.

    Args:
        root (str or pathlib.Path): Root directory of the nuScenes dataset.
        version (str): Dataset version. Default: ``"v1.0-mini"``.
        split (str): One of ``"train"``, ``"val"``, or ``"test"``, depending on
            ``version``, or ``"all"`` for every scene in the tables.
            Default: ``"train"``.
        target_keys (collection of str or "all", optional): Target keys to
            return. If ``None`` (default), returns ``"boxes"`` and
            ``"labels"``. If ``"all"``, returns every available key. Can also be
            a collection of strings for fine grained access. Available keys
            are ``"boxes"``, ``"labels"``, and ``"map"``.
        transforms (Callable, optional): A function/transform that takes input
            sample and its target as entry and returns a transformed version.
        num_sweeps (int): Number of lidar sweeps to aggregate into each sample,
            counting the key-frame. When greater than 1, the preceding sweeps
            are motion-compensated into the key-frame lidar frame and a trailing
            time-offset column (seconds before the key-frame) is appended to
            every point. Scenes shorter than ``num_sweeps`` contribute as many
            sweeps as are available. Default: ``1``.
        min_distance (float): Remove points with ``abs(x)`` and ``abs(y)``
            below this value from each sweep, in its own sensor frame, before
            accumulation. Default: ``0.0`` (off).
        map_size (tuple of float): Extent ``(x, y)`` in meters of the map
            patch centered on the lidar. Default: ``(100.0, 100.0)``.
        map_resolution (float): Edge length in meters of a map cell. Each
            extent in ``map_size`` is rounded to a whole number of cells.
            Default: ``0.5``.
        box_format (~vision3d.tensors.BoundingBox3DFormat or str): Format of
            the returned boxes. One of ``"XYZLWHY"``, ``"XYZLWHYPR"``, or
            ``"XYZLWHQ"``. Default: ``"XYZLWHY"``.
        download (bool, optional): If true, downloads the dataset from the
            internet and puts it in root directory. If dataset is already
            downloaded, it is not downloaded again. Only the small
            ``v1.0-mini`` version is downloaded. Download other versions from
            the `AWS Open Data registry
            <https://registry.opendata.aws/motional-nuscenes/>`_. With
            ``"map"`` in ``target_keys``, the map expansion is downloaded too,
            for any version.
    """

    # Camera ordering for consistent multi-camera tensor layout
    camera_names: ClassVar[tuple[str, ...]] = (
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_FRONT_LEFT",
    )
    # Row-major layout matching the physical rig. Indices reference
    # ``camera_names`` positions. Rows may have different lengths.
    camera_grid: ClassVar[tuple[tuple[int, ...], ...] | None] = (
        (5, 0, 1),  # CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT
        (2, 3, 4),  # CAM_BACK_RIGHT,  CAM_BACK,  CAM_BACK_LEFT
    )

    classes: ClassVar[tuple[str, ...]] = _DETECTION_NAMES
    # Fine-grained ``category.name`` to ``classes`` entry. Unmapped
    # categories are skipped when loading annotations.
    category_map: ClassVar[dict[str, str]] = _CATEGORY_TO_DETECTION
    # Map expansion layers returned as map channels, in channel order.
    map_layers: ClassVar[tuple[str, ...]] = _MAP_DEFAULT_LAYERS

    _available_target_keys: ClassVar[frozenset[str]] = frozenset(
        {"boxes", "labels", "map"}
    )
    _default_target_keys: ClassVar[frozenset[str]] = frozenset({"boxes", "labels"})

    data_url: ClassVar[str] = (
        "https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/"
    )
    mini_archive: ClassVar[str] = "v1.0-mini.tgz"
    mini_archive_md5: ClassVar[str] = "dc2267f6e62b221efb9575929028603b"
    map_archive: ClassVar[str] = "nuScenes-map-expansion-v1.3.zip"
    map_archive_md5: ClassVar[str] = "b3a717def24130beb4becdbbd8c8cd56"

    def __init__(
        self,
        root: str | os.PathLike[str],
        version: str = "v1.0-mini",
        split: str = "train",
        target_keys: Collection[str] | Literal["all"] | None = None,
        transforms: Any | None = None,
        num_sweeps: int = 1,
        min_distance: float = 0.0,
        map_size: tuple[float, float] = (100.0, 100.0),
        map_resolution: float = 0.5,
        box_format: BoundingBox3DFormat | str = BoundingBox3DFormat.XYZLWHY,
        download: bool = False,
    ) -> None:
        if isinstance(box_format, str):
            box_format = BoundingBox3DFormat[box_format.upper()]
        if box_format not in _BOX_FORMATS:
            supported = ", ".join(fmt.value for fmt in _BOX_FORMATS)
            raise ValueError(
                f"box_format must be one of {supported}, got {box_format.value}."
            )
        self.box_format = box_format
        self.target_keys: frozenset[str] = frozenset(
            parse_target_keys(
                target_keys,
                available=self._available_target_keys,
                default=self._default_target_keys,
            )
        )
        if num_sweeps < 1:
            raise ValueError(f"num_sweeps must be >= 1, got {num_sweeps}.")
        if min_distance < 0:
            raise ValueError(f"min_distance must be >= 0, got {min_distance}.")
        if map_resolution <= 0:
            raise ValueError(f"map_resolution must be > 0, got {map_resolution}.")
        if len(map_size) != 2:
            raise ValueError(f"map_size must have two extents, got {map_size}.")
        height, width = (round(extent / map_resolution) for extent in map_size)
        if min(height, width) < 1:
            msg = (
                f"map_size must span at least one cell, got {map_size} at "
                f"resolution {map_resolution}."
            )
            raise ValueError(msg)
        self._map_grid_size = (height, width)
        unknown = sorted(set(self.map_layers) - set(_MAP_LAYERS))
        if unknown:
            raise ValueError(f"map_layers has unknown map layers: {unknown}.")
        self.map_colors = [
            ImageColor.getrgb(_MAP_LAYER_COLORS[name])[:3] for name in self.map_layers
        ]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        unknown = sorted(set(self.category_map.values()) - set(self.class_to_idx))
        if unknown:
            raise ValueError(
                f"category_map maps to names missing from classes: {unknown}."
            )
        self.root = Path(root)
        self.version = version
        self.split = split
        self.transforms = transforms
        self.num_sweeps = num_sweeps
        self.min_distance = min_distance
        self.map_size = map_size
        self.map_resolution = map_resolution

        if download:
            self.download()
        if not self._check_exists():
            raise RuntimeError(
                f"Dataset not found at {str(self.root)!r}. "
                f"You may use download=True to download the v1.0-mini version. "
                f"Download other versions from "
                f"https://registry.opendata.aws/motional-nuscenes/."
            )

        self._nusc = _NuScenesDB(dataroot=self.root, version=version)

        # Collect sample tokens for the requested split
        split_scenes = _get_split_scenes(version, split)
        self._sample_tokens: list[str] = []
        locations: set[str] = set()
        for scene in self._nusc.scene:
            if split_scenes is None or scene["name"] in split_scenes:
                locations.add(self._nusc.get("log", scene["log_token"])["location"])
                token = scene["first_sample_token"]
                while token:
                    self._sample_tokens.append(token)
                    sample = self._nusc.get("sample", token)
                    token = sample["next"]

        self._maps: dict[str, _NuScenesMap] = {}
        if "map" in self.target_keys:
            for location in sorted(locations):
                path = self.root / "maps" / "expansion" / f"{location}.json"
                if not path.is_file():
                    msg = (
                        f"nuScenes map expansion not found at {str(path)!r}. "
                        "You may use download=True to download it."
                    )
                    raise FileNotFoundError(msg)
                self._maps[location] = _NuScenesMap(path, self.map_layers)

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self._sample_tokens)

    def _check_exists(self) -> bool:
        return (self.root / self.version).is_dir()

    def _check_map_exists(self) -> bool:
        return (self.root / "maps" / "expansion").is_dir()

    def download(self) -> None:
        """Download the nuScenes dataset if it doesn't exist already.

        Only the small ``v1.0-mini`` version is downloaded. Download other
        versions from the `AWS Open Data registry
        <https://registry.opendata.aws/motional-nuscenes/>`_. With ``"map"``
        in ``target_keys``, the map expansion is downloaded.

        Raises:
            RuntimeError: If ``version`` is not ``"v1.0-mini"`` and its tables
                are missing.
        """
        if not self._check_exists():
            if self.version != "v1.0-mini":
                msg = (
                    f"Automatic download is only supported for v1.0-mini. Got "
                    f"version={self.version!r}. Download other versions from "
                    f"https://registry.opendata.aws/motional-nuscenes/."
                )
                raise RuntimeError(msg)
            self.root.mkdir(parents=True, exist_ok=True)
            download_and_extract_archive(
                url=f"{self.data_url}{self.mini_archive}",
                download_root=str(self.root),
                filename=self.mini_archive,
                md5=self.mini_archive_md5,
            )
        if "map" in self.target_keys and not self._check_map_exists():
            download_and_extract_archive(
                url=f"{self.data_url}{self.map_archive}",
                download_root=str(self.root / "maps"),
                filename=self.map_archive,
                md5=self.map_archive_md5,
            )

    @override
    def __getitem__(self, index: int) -> tuple[FusionInputs, SampleTargets]:
        """Load a single sample.

        Args:
            index (int): Index.

        Returns:
            Tuple of ``(inputs, targets)``.

            **inputs** is a dict with keys:

            - ``"points"``: :class:`PointCloud3D` in lidar frame ``[N, 5]``
              (x, y, z, intensity, ring_index). With ``num_sweeps > 1`` the
              shape is ``[N, 6]`` with a trailing time-offset column (seconds
              before the key-frame).
            - ``"images"``: :class:`CameraImages` ``[6, 3, H, W]``.
            - ``"extrinsics"``: :class:`CameraExtrinsics` ``[6, 4, 4]``
              (lidar-to-camera).
            - ``"intrinsics"``: :class:`CameraIntrinsics` ``[6, 3, 3]``.

            **targets** is a dict with the keys selected by ``target_keys``:

            - ``"boxes"``: :class:`BoundingBoxes3D` in lidar frame,
              format ``box_format``.
            - ``"labels"``: :class:`~torch.Tensor` of class indices.
            - ``"map"``: :class:`GridMask3D` ``[C, H, W]`` of booleans, one
              channel per entry of ``map_layers``. The patch is centered on
              the lidar and aligned with its yaw. It lies in the global plane
              ``z = 0`` at the height of the ego poses.
        """
        sample = self._nusc.get("sample", self._sample_tokens[index])

        # Lidar
        lidar_data = self._nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_ego_pose = self._nusc.get("ego_pose", lidar_data["ego_pose_token"])
        lidar_calib = self._nusc.get(
            "calibrated_sensor", lidar_data["calibrated_sensor_token"]
        )

        # Transform from lidar to global
        lidar_to_global = _make_transform(
            lidar_ego_pose["translation"],
            lidar_ego_pose["rotation"],
        ) @ _make_transform(
            lidar_calib["translation"],
            lidar_calib["rotation"],
        )

        if self.num_sweeps > 1:
            points = self._load_lidar_sweeps(lidar_data, lidar_to_global)
        else:
            points = self._load_lidar(lidar_data)

        # Cameras
        images_list = []
        intrinsics_list = []
        extrinsics_list = []
        for cam_name in self.camera_names:
            cam_data = self._nusc.get("sample_data", sample["data"][cam_name])
            cam_calib = self._nusc.get(
                "calibrated_sensor", cam_data["calibrated_sensor_token"]
            )
            cam_ego_pose = self._nusc.get("ego_pose", cam_data["ego_pose_token"])

            # Camera image
            img = self._load_image(cam_data)
            images_list.append(img)

            # Intrinsics
            K = torch.tensor(cam_calib["camera_intrinsic"], dtype=torch.float32)
            # nuScenes places pixel centers on integers. Shift cx and cy by
            # half a pixel to match CameraIntrinsics.
            K[:2, 2] += 0.5
            intrinsics_list.append(K)

            # Extrinsics: lidar-to-camera
            cam_to_global = _make_transform(
                cam_ego_pose["translation"],
                cam_ego_pose["rotation"],
            ) @ _make_transform(
                cam_calib["translation"],
                cam_calib["rotation"],
            )
            lidar_to_cam = torch.linalg.inv(cam_to_global) @ lidar_to_global
            extrinsics_list.append(lidar_to_cam)

        inputs: FusionInputs = {
            "points": PointCloud3D(points),
            "images": CameraImages(torch.stack(images_list)),
            "extrinsics": CameraExtrinsics(torch.stack(extrinsics_list)),
            "intrinsics": CameraIntrinsics(
                torch.stack(intrinsics_list),
                image_size=(images_list[0].shape[-2], images_list[0].shape[-1]),
            ),
        }

        # Annotations (in global frame -> convert to lidar frame)
        annotations = self._load_annotations(sample, lidar_to_global)
        targets: SampleTargets = {}
        if "boxes" in self.target_keys:
            targets["boxes"] = annotations["boxes"]
        if "labels" in self.target_keys:
            targets["labels"] = annotations["labels"]
        if "map" in self.target_keys:
            targets["map"] = self._load_map(sample, lidar_to_global)

        if self.transforms is not None:
            inputs, targets = self.transforms(inputs, targets)

        return inputs, targets

    def _load_lidar(self, lidar_data: _SampleData) -> Tensor:
        path = self.root / lidar_data["filename"]
        points = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
        return filter_close_points_point_cloud(
            torch.from_numpy(points), radius=self.min_distance
        )

    def _load_lidar_sweeps(
        self, lidar_data: _SampleData, lidar_to_global: Tensor
    ) -> Tensor:
        """Aggregate up to ``num_sweeps`` lidar sweeps into the key-frame frame.

        Walks the ``prev`` chain back from the key-frame, motion-compensating
        each sweep into the key-frame lidar frame and appending a time-offset
        column (seconds before the key-frame). The walk stops early at the
        start of a scene, so fewer than ``num_sweeps`` sweeps may be returned.

        Returns:
            ``[N, 6]`` point cloud (x, y, z, intensity, ring_index, time).
        """
        global_to_lidar = torch.linalg.inv(lidar_to_global)
        keyframe_time = lidar_data["timestamp"]

        sweeps: list[Tensor] = []
        transforms: list[Tensor] = []
        time_offsets: list[float] = []
        sweep_data = lidar_data
        for _ in range(self.num_sweeps):
            sweeps.append(self._load_lidar(sweep_data))
            sweep_ego_pose = self._nusc.get("ego_pose", sweep_data["ego_pose_token"])
            sweep_calib = self._nusc.get(
                "calibrated_sensor", sweep_data["calibrated_sensor_token"]
            )
            sweep_to_global = _make_transform(
                sweep_ego_pose["translation"],
                sweep_ego_pose["rotation"],
            ) @ _make_transform(
                sweep_calib["translation"],
                sweep_calib["rotation"],
            )
            transforms.append(global_to_lidar @ sweep_to_global)
            # nuScenes timestamps are microseconds.
            time_offsets.append((keyframe_time - sweep_data["timestamp"]) / 1e6)
            # An empty prev marks the start of the scene: stop with the sweeps
            # gathered so far rather than crossing into the previous scene.
            if not sweep_data["prev"]:
                break
            sweep_data = self._nusc.get("sample_data", sweep_data["prev"])

        return accumulate_sweeps(
            sweeps,
            torch.stack(transforms),
            torch.tensor(time_offsets, dtype=torch.float32),
        )

    def _load_image(self, cam_data: _SampleData) -> Tensor:
        path = self.root / cam_data["filename"]
        img = decode_image(path, mode="RGB")  # [3, H, W] uint8
        return img.float() / 255.0

    def _load_annotations(
        self, sample: _Sample, lidar_to_global: Tensor
    ) -> SampleTargets:
        """Load annotations and convert from global to lidar frame.

        Returns:
            Dict with ``"boxes"`` (:class:`BoundingBoxes3D` in
            ``box_format``), ``"labels"`` (int tensor).
        """
        global_to_lidar = torch.linalg.inv(lidar_to_global)

        label_ids: list[int] = []
        boxes: list[list[float]] = []
        rotations: list[list[float]] = []

        for ann_token in sample["anns"]:
            ann = self._nusc.get("sample_annotation", ann_token)
            det_name = self.category_map.get(ann["category_name"])
            if det_name is None:
                continue
            label_ids.append(self.class_to_idx[det_name])

            # Center: global -> lidar
            center_global = torch.tensor(
                [*ann["translation"], 1.0], dtype=torch.float32
            )
            center_lidar = (global_to_lidar @ center_global)[:3]

            # Dimensions: nuScenes stores (w, l, h), we want (l, w, h)
            w, l, h = ann["size"]

            boxes.append([*center_lidar.tolist(), l, w, h])
            rotations.append(ann["rotation"])

        if not boxes:
            return {
                "boxes": BoundingBoxes3D(
                    torch.zeros(0, self.box_format.num_values),
                    format=self.box_format,
                ),
                "labels": torch.zeros(0, dtype=torch.int64),
            }

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        rotation = _global_quaternions_to_lidar(
            torch.tensor(rotations, dtype=torch.float64),
            global_to_lidar[:3, :3].double(),
        )
        if self.box_format is not BoundingBox3DFormat.XYZLWHQ:
            angles = _quaternion_to_euler(rotation)
            if self.box_format is BoundingBox3DFormat.XYZLWHY:
                angles = angles[:, :1]
            # Wrap after the cast to float32, which can round angles to -pi.
            rotation = _wrap_angle(angles.float())
        boxes_tensor = torch.cat([boxes_tensor, rotation.float()], dim=1)
        return {
            "boxes": BoundingBoxes3D(boxes_tensor, format=self.box_format),
            "labels": torch.tensor(label_ids, dtype=torch.int64),
        }

    def _load_map(self, sample: _Sample, lidar_to_global: Tensor) -> GridMask3D:
        """Rasterize the map patch around the lidar.

        The patch lies in the global plane ``z = 0``, with the global ``z`` axis
        as its projection direction. Its ``affine`` carries the roll and pitch
        of the lidar.

        Returns:
            ``[C, H, W]`` boolean :class:`GridMask3D` in the lidar frame.
        """
        height, width = self._map_grid_size
        res = self.map_resolution
        scene = self._nusc.get("scene", sample["scene_token"])
        location = self._nusc.get("log", scene["log_token"])["location"]

        lidar_to_global64 = lidar_to_global.double()
        x, y = lidar_to_global64[:2, 3].tolist()
        heading = lidar_to_global64[:2, 0]
        cos, sin = (heading / heading.norm()).tolist()

        patch_to_global = torch.tensor(
            [
                [cos, -sin, 0.0, x],
                [sin, cos, 0.0, y],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        # Index columns are ordered (d, h, w). The d column is parallel to the
        # global z axis, the projection direction of the planar grid. The cell
        # (0, 0, 0) is centered half a cell inside the patch corner.
        x_min, y_min = -height * res / 2, -width * res / 2
        cell_to_patch = torch.tensor(
            [
                [0.0, res, 0.0, x_min + res / 2],
                [0.0, 0.0, res, y_min + res / 2],
                [res, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        cell_to_global = patch_to_global @ cell_to_patch
        affine = torch.linalg.inv(lidar_to_global64) @ cell_to_global

        # PIL draws in (column, row) = (w, h). Global map points lie at z = 0,
        # so only the x, y, and constant columns of the inverse are needed.
        global_to_cell = torch.linalg.inv(cell_to_global)[[2, 1]][:, [0, 1, 3]].numpy()
        radius = np.hypot(height, width) * res / 2
        bounds = np.array([x - radius, y - radius, x + radius, y + radius])

        location_map = self._maps[location]
        channels = [
            location_map.rasterize(name, global_to_cell, (height, width), bounds)
            for name in self.map_layers
        ]
        return GridMask3D(torch.from_numpy(np.stack(channels)), affine=affine)


def _get_split_scenes(version: str, split: str) -> frozenset[str] | None:
    """Return the set of scene names for ``(version, split)``.

    Returns:
        The scene names to keep, or ``None`` for ``split="all"``, meaning every
        scene in the tables.

    Raises:
        ValueError: If the version/split combination is not supported.
    """
    # Checked before ``version``, so that datasets merely laid out like
    # nuScenes may use a version name of their own.
    if split == "all":
        return None
    if version not in _VERSION_SPLITS:
        msg = f"Unsupported version: {version!r}"
        raise ValueError(msg)
    split_map = _VERSION_SPLITS[version]
    if split not in split_map:
        valid = ", ".join(repr(k) for k in (*split_map, "all"))
        msg = f"Unsupported split {split!r} for version {version!r}. Valid combinations are: {valid}"
        raise ValueError(msg)
    return frozenset(split_map[split])


def _make_transform(translation: list[float], rotation_wxyz: list[float]) -> Tensor:
    """Build a 4x4 transform from translation + quaternion ``(w, x, y, z)``.

    Returns:
        ``[4, 4]`` homogeneous transform matrix.
    """
    rot = _quaternion_to_rotation_matrix(
        torch.tensor(rotation_wxyz, dtype=torch.float64)
    )
    T = torch.eye(4, dtype=torch.float32)
    T[:3, :3] = rot.float()
    T[:3, 3] = torch.tensor(translation, dtype=torch.float32)
    return T


def _global_quaternions_to_lidar(
    rotation_wxyz: Tensor, global_to_lidar_rot: Tensor
) -> Tensor:
    """Rotate global-frame box quaternions into the lidar frame.

    Args:
        rotation_wxyz: Box quaternions ``[N, 4]`` in wxyz format (global
            frame).
        global_to_lidar_rot: ``[3, 3]`` rotation from global to lidar.

    Returns:
        Canonical unit quaternions ``[N, 4]`` in wxyz format (lidar frame).
    """
    global_to_lidar_q = _rotation_matrix_to_quaternion(global_to_lidar_rot)
    q = _quaternion_multiply(global_to_lidar_q, rotation_wxyz)
    return _quaternion_canonical(q / q.norm(dim=-1, keepdim=True))


def _layer_geometries(
    records: list[dict[str, Any]],
    polygons: dict[str, dict[str, Any]],
    lines: dict[str, dict[str, Any]],
    nodes: _MapNodes,
) -> list[_MapGeometry]:
    """Build the geometries of one map expansion layer.

    Returns:
        The layer's polygons and lines, skipping any without vertices.
    """
    polygon_tokens: dict[str, None] = {}
    line_tokens: dict[str, None] = {}
    for record in records:
        if "line_token" in record:
            line_tokens[record["line_token"]] = None
        elif "polygon_tokens" in record:
            polygon_tokens.update(dict.fromkeys(record["polygon_tokens"]))
        else:
            polygon_tokens[record["polygon_token"]] = None
    geoms = [_polygon_geometry(polygons[t], nodes) for t in polygon_tokens]
    geoms += [
        _MapGeometry(nodes[lines[t]["node_tokens"]], holes=[]) for t in line_tokens
    ]
    return [geom for geom in geoms if len(geom.points)]


def _polygon_geometry(record: dict[str, Any], nodes: _MapNodes) -> _MapGeometry:
    """Build the geometry of a map expansion ``polygon`` record.

    Note:
        Unlike the devkit, polygons that shapely considers invalid are kept.
        They are mostly roads whose outline touches itself.

    Returns:
        The polygon's outline and its non-empty holes.
    """
    holes = [
        nodes[hole["node_tokens"]] for hole in record["holes"] if hole["node_tokens"]
    ]
    return _MapGeometry(nodes[record["exterior_node_tokens"]], holes)


def _to_cells(points: np.ndarray, global_to_cell: np.ndarray) -> list[int]:
    """Map global ``(x, y)`` vertices to flat integer cell coordinates for PIL.

    Returns:
        ``[column0, row0, column1, row1, ...]`` rounded to the nearest cell
        center.
    """
    # Note: the nuscenes-devkit incorrectly truncates line vertices, which
    # shifts its lines half a cell off its polygons. See
    # https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/map_expansion/map_api.py#L1839-L1843
    # We round to keep lines aligned with polygons.
    cells = points @ global_to_cell[:, :2].T + global_to_cell[:, 2]
    return np.rint(cells).astype(np.int64).ravel().tolist()
