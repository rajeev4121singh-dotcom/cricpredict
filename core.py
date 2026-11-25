
from collections import defaultdict
import numpy as np
import pandas as pd


# Serializable default functions

def default_duel():
    return [0, 0, 0, 0, 0]


def default_bowl():
    return [0, 0, 0]


def stats(a):
    return [len(a), np.mean(a) if a else np.nan]


class History:

    def __init__(self):

        self.form = defaultdict(list)
        self.venue = defaultdict(list)
        self.opp = defaultdict(list)

        self.duel = defaultdict(default_duel)
        self.bowl = defaultdict(default_bowl)

        self.last = {}
        self.ground = defaultdict(list)

    def features(self, p, f, v, o, bowlers, date, pos, innings):

        a = self.form[p, f]

        x = {
            'format': f,
            'venue': v,
            'opposition': o,
            'position': pos,
            'innings': innings,
            'career_n': len(a),
            'career_mean': np.mean(a) if a else np.nan,
            'rest_days': (
                pd.Timestamp(date) -
                pd.Timestamp(self.last[p, f])
            ).days if (p, f) in self.last else np.nan
        }

        for n in [5, 10, 20]:

            z = a[-n:]

            x[f'avg{n}'] = np.mean(z) if z else np.nan
            x[f'std{n}'] = np.std(z) if z else np.nan

        for k, z in [
            ('venue', self.venue[p, f, v]),
            ('opp', self.opp[p, f, o]),
            ('ground', self.ground[f, v])
        ]:

            x[k + '_n'], x[k + '_mean'] = stats(z)

        for i, b in enumerate(bowlers[:11]):

            r, balls, w, dots, bounds = self.duel[p, b, f]

            br, bb, bw = self.bowl[b, f]

            prefix = f'b{i + 1}_'

            x.update({
                prefix + 'balls': balls,
                prefix + 'runs': r,
                prefix + 'outs': w,
                prefix + 'sr': (
                    100 * r / balls if balls else np.nan
                ),
                prefix + 'dot': (
                    dots / balls if balls else np.nan
                ),
                prefix + 'boundary': (
                    bounds / balls if balls else np.nan
                ),
                prefix + 'economy': (
                    6 * br / bb if bb else np.nan
                ),
                prefix + 'wicket_rate': (
                    bw / bb if bb else np.nan
                )
            })

        x['bowler_count'] = len(bowlers)

        return x

    def update(self, rows, deliveries):

        for p, f, v, o, bs, date, pos, inn, r in rows:

            self.form[p, f].append(r)
            self.venue[p, f, v].append(r)
            self.opp[p, f, o].append(r)
            self.ground[f, v].append(r)

            self.last[p, f] = date

        for p, b, f, r, ball, w, dot, bound, charged, legal in deliveries:

            a = self.duel[p, b, f]

            a[0] += r
            a[1] += ball
            a[2] += w
            a[3] += dot
            a[4] += bound

            a = self.bowl[b, f]

            a[0] += charged
            a[1] += legal
            a[2] += w
