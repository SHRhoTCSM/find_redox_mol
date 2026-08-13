
"""
preprocess_fragment_v3.py

Fragment preprocessing for electrolyte clusters.

Changes from v2:
- fragment class is not the primary identity
- molecule name mapping added
- formula retained
- unknown molecules are allowed
- functional class kept as optional descriptor

Designed for:
LiPF6 + EC/DMC/EMC/DEC/FEC/other electrolyte clusters
"""

from collections import Counter, deque
import json
import numpy as np

ELEMENT_Z = {
    "H":1, "C":6, "N":7, "O":8,
    "F":9, "P":15, "Li":3
}

# Known molecule database (expandable)
MOLECULE_DB = {
    "C3H4O3": "EC",
    "C3H6O3": "DMC",
    "C4H8O3": "EMC",
    "C5H10O3": "DEC",
    "F6P": "PF6",
    "Li": "Li",
}

ION_CHARGE = {
    "Li": 1,
    "PF6": -1,
}

COVALENT_RADIUS = {
    "H":0.31,
    "C":0.76,
    "N":0.71,
    "O":0.66,
    "F":0.57,
    "P":1.07,
    "Li":1.28,
}

TOL = 0.25


def read_xyz(path):
    with open(path) as f:
        n=int(f.readline())
        f.readline()

        elems=[]
        xyz=[]

        for _ in range(n):
            t=f.readline().split()
            elems.append(t[0])
            xyz.append([float(x) for x in t[1:4]])

    return elems, np.array(xyz)


def is_bond(e1,e2,d):

    cutoff = (
        COVALENT_RADIUS[e1]
        +
        COVALENT_RADIUS[e2]
        +
        TOL
    )

    return d < cutoff


def detect_fragments(elems, xyz):

    # Li is treated as an ion
    idx=[i for i,e in enumerate(elems) if e!="Li"]

    adj={i:set() for i in idx}

    for a,i in enumerate(idx):
        for j in idx[a+1:]:

            if is_bond(
                elems[i],
                elems[j],
                np.linalg.norm(xyz[i]-xyz[j])
            ):
                adj[i].add(j)
                adj[j].add(i)

    fragments=[]
    visited=set()

    for i in idx:
        if i in visited:
            continue

        frag=[]
        q=deque([i])

        while q:
            u=q.popleft()

            if u in visited:
                continue

            visited.add(u)
            frag.append(u)
            q.extend(adj[u]-visited)

        fragments.append(frag)

    for i,e in enumerate(elems):
        if e=="Li":
            fragments.append([i])

    return fragments


def get_formula(indices, elems):

    c=Counter(elems[i] for i in indices)

    order=["C","H","N","O","F","P","Li"]

    return "".join(
        f"{e}{c[e] if c[e]>1 else ''}"
        for e in order
        if c[e]
    )


def identify_name(formula):

    return MOLECULE_DB.get(
        formula,
        "Unknown"
    )


def identify_class(name, formula):

    if name in ["EC","DMC","EMC","DEC"]:
        return "carbonate"

    if name=="PF6":
        return "anion"

    if name=="Li":
        return "cation"

    return "unknown"


def fragment_charge(name):

    return ION_CHARGE.get(name,0)


def electron_count(elems, charge):

    return sum(ELEMENT_Z[e] for e in elems)-charge


def estimate_spin(elems, charge):

    ne=electron_count(elems,charge)

    return 0 if ne%2==0 else 1


def preprocess(path):

    elems,xyz=read_xyz(path)

    fragments=[]
    cluster_charge=0

    for i,atoms in enumerate(
        detect_fragments(elems,xyz)
    ):

        formula=get_formula(atoms,elems)
        name=identify_name(formula)
        q=fragment_charge(name)

        cluster_charge += q

        fragments.append({
            "fragment_id":i,
            "name":name,
            "formula":formula,
            "class":identify_class(name,formula),
            "charge":q,
            "atom_indices":atoms
        })


    return {
        "file":str(path),
        "cluster_charge":cluster_charge,
        "neutral_spin":estimate_spin(
            elems,
            cluster_charge
        ),
        "reduction":{
            "charge":cluster_charge-1,
            "spin":estimate_spin(elems,cluster_charge-1)
        },
        "oxidation":{
            "charge":cluster_charge+1,
            "spin":estimate_spin(elems,cluster_charge+1)
        },
        "fragments":fragments
    }


if __name__=="__main__":

    import sys

    result=preprocess(sys.argv[1])

    print(json.dumps(result,indent=2))
