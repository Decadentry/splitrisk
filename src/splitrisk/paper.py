"""Published summaries of Stangvaltaite-Mouhat et al. (BMC Oral Health 2026, doi:10.1186/s12903-026-09819-w).

Every number here is copied from the open-access article (Table 1, Table 2, Textbox 1, abstract).
No individual data are used or available.
"""

from __future__ import annotations

SOURCE_DOI = "10.1186/s12903-026-09819-w"

#: Table 2 odds ratios (multivariable logistic model on the Lasso-selected predictors).
ODDS_RATIOS = {
    "d3mft5": 1.09,  # d3mft at age 5 years, per unit
    "varnish": 2.33,  # caries control method: fluoride varnish (ref fissure sealant)
    "grade12": 2.22,  # occlusal surface baseline status: caries grade 1-2 (ref sound)
    "no_toothpaste": 1.44,  # fluoride toothpaste: not usually (ref usually)
}
OR_CI = {
    "d3mft5": (1.01, 1.17),
    "varnish": (1.25, 4.35),
    "grade12": (1.16, 4.26),
    "no_toothpaste": (0.35, 5.94),
}

#: Textbox 1 worked example (values, approximate points, estimated probability).
TEXTBOX_PROFILE = {"d3mft5": 5, "grade12": 1, "varnish": 1, "no_toothpaste": 1}
TEXTBOX_POINTS = {"d3mft5": 2.5, "grade12": 4.5, "varnish": 4.25, "no_toothpaste": 2.0}
TEXTBOX_TOTAL_POINTS = 13.25
TEXTBOX_PROBABILITY = 0.22
D3MFT_RANGE = (0, 20)  # axis range in Fig. 1

#: Table 1 (tooth level n = 660 first permanent molars in 330 children; 51 teeth with the outcome).
N_CHILDREN = 330
N_TEETH = 660
N_EVENTS = 51
EVENTS_BY_METHOD = {"sealant": 17, "varnish": 34}  # out of 330 teeth each
TEETH_BY_METHOD = {"sealant": 330, "varnish": 330}
BASELINE_STATUS = {"sound": (508, 36), "grade12": (101, 15)}  # (intact, caries)
D3MFT5_MEAN_SD = {"intact": (2.23, 2.98), "caries": (3.35, 3.60)}
TOOTHPASTE_PATIENTS = {"usually": (265, 43), "not_usually": (16, 1)}  # (intact, caries), patient level n = 325

#: Children with at least one affected tooth: every patient-level row of Table 1 sums to 46 in the
#: caries column (sex 25+21, county 8+9+29, clinician 29+17, brushing 38+8, parents' help 26+20).
CHILDREN_WITH_EVENT = 46

#: Reported discrimination.
AUROC = (0.69, 0.62, 0.77)
AUROC_FIG2 = 0.694
CINDEX_TRAIN = (0.68, 0.60, 0.76)
CINDEX_VALID = (0.67, 0.59, 0.74)

#: Candidate predictors offered to the Lasso (Methods), with model degrees of freedom.
CANDIDATE_PREDICTORS = {
    "age": 1,
    "sex": 1,
    "d3mft5": 1,
    "plaque": 1,
    "baseline_status": 1,
    "jaw": 1,
    "brushing": 1,
    "fluoride_supplements": 1,
    "fluoride_toothpaste": 1,
    "parents_help": 1,
    "sugar_diet": 1,
    "county": 2,
    "clinician": 1,
    "caries_control_method": 1,
}


def candidate_df() -> int:
    """Total candidate degrees of freedom offered to the Lasso (15)."""
    return sum(CANDIDATE_PREDICTORS.values())
