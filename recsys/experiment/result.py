import numpy as np
NUM_FMT = '{:.4f}'

def _table_format(
    data,
    headers=None,
    index=None,
    extra_spaces=0,
    h_bars=None,  # Row indices that start with a horizontal rule.
):
    if headers is not None:
        data.insert(0, headers)
    if index is not None:
        index.insert(0, 'Model')
        for idx, row in zip(index, data):
            row.insert(0, idx)
    column_widths = np.asarray([[len(str(v)) for v in row] for row in data]).max(axis=0)
    row_fmt = ' | '.join(['{:>%d}' % (w + extra_spaces) for w in column_widths][1:]) + '\n'
    if index is not None:
        row_fmt = '{:<%d} | ' % (column_widths[0] + extra_spaces) + row_fmt
    output = ''
    for i, row in enumerate(data):
        if h_bars is not None and i in h_bars:
            output += row_fmt.format(*['-' * (w + extra_spaces) for w in column_widths]).replace('|', '+')
        output += row_fmt.format(*row)
    return output

class Result:
    """Store aggregate scores, per-user scores, and timings for one model."""

    def __init__(
        self,
        model_name,
        metric_avg_results,
        metric_user_results,
    ):
        self.model_name = model_name
        self.metric_avg_results = metric_avg_results
        self.metric_user_results = metric_user_results

    def __str__(self):
        headers = list(self.metric_avg_results.keys())
        data = [[NUM_FMT.format(v) for v in self.metric_avg_results.values()]]
        return _table_format(data, headers, index=[self.model_name], h_bars=[1])


class ExperimentResult(list):
    """Collect and display results for multiple models."""

    def to_records(self):
        """Export full-precision scores and use None for undefined values."""
        def scores(values):
            return {name: float(value) if value is not None and np.isfinite(value)
                    else None for name, value in values.items()}

        records = []
        for result in self:
            records.append({'model': result.model_name,
                            'metrics': scores(result.metric_avg_results)})
        return records

    def __str__(self):
        if not self:
            return 'No evaluation results.\n'
        headers = list(self[0].metric_avg_results.keys())
        data, index = ([], [])
        for r in self:
            data.append([NUM_FMT.format(r.metric_avg_results[m]) for m in headers])
            index.append(r.model_name)
        return _table_format(data, headers, index, h_bars=[1])
