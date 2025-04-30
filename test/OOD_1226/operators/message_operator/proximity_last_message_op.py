from operators.base_operator import ProximityPprApproxMessageOp


class ProximityLastMessageOp(ProximityPprApproxMessageOp):
    def __init__(self):
        super(ProximityLastMessageOp, self).__init__()
        self.aggr_type = "last"

    def combine(self, one_feat_list, two_feat_list):
        return one_feat_list[-1], two_feat_list[-1]
