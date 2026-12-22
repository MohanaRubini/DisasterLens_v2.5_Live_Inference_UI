"""Combine local and contextual building predictions using the CIT development configuration."""
import numpy as np
def decide(a,h,r,f,q,local,neutral):
    # Keep the existing destroyed branch. For major require strong damage
    # evidence plus support from a separate major-vs-minor classifier.
    u,v=q.T
    any_partial=.35*h[:,1:3].sum(1)+.25*r[:,1:3].sum(1)+.2*a[:,1:3].sum(1)+.2*u
    minor=.15*(h[:,1]+r[:,1]+f[:,1]+a[:,1])+.2*local+.2*neutral
    major=(any_partial>=.70)&(v>=.25)
    destroyed=(a.argmax(1)==3)&(a[:,3]>=.40)
    ambiguous=(minor>=.45)|((any_partial>=.70)&(v>=.20))|((a.argmax(1)==3)&(a[:,3]<.40))
    return np.select([destroyed,major,minor>=.44,ambiguous],[3,2,1,4],default=0)
def infer(net,head,a,b,polys):
    from features import features
    from crops import examples
    from texture import textures
    from ensemble import trees,roofprob
    from refit import inputs
    from specialist import specialize,probabilities
    from minor import variables
    x=features(net,a,b,polys)
    patches=examples(a,b,polys)
    tex=textures(patches)
    m=inputs(x,tex)
    loc=variables(x,tex)
    return decide(head.predict_proba(x),trees('hist').predict_proba(m),roofprob(patches),
        trees('forest').predict_proba(m),probabilities(trees('specialist'),specialize(x,tex)),
        trees('localized').predict_proba(loc)[:,1],trees('neutral').predict_proba(loc)[:,1])
