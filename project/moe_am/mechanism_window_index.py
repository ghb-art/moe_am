"""Small coordinate-only indices for contiguous same-request windows.

No branch vector or projected window is copied into this index.  The caller
owns keys for decode zero and for each subsequent endpoint, and applies the
per-request causal eligibility mask before selection.
"""


class WindowCoordinates:
    def __init__(self, coordinates):
        coords=tuple((str(r),int(u)) for r,u in coordinates)
        if coords!=tuple(sorted(coords)) or len(set(coords))!=len(coords):
            raise ValueError('Coordinates must be sorted and unique')
        if any(u<1 for _,u in coords):raise ValueError('Decode zero is not an endpoint')
        self.coordinates=coords
        self.endpoint_position={coord:i for i,coord in enumerate(coords)}
        self.request_ids=tuple(sorted({rid for rid,_ in coords}))
        self.first_position={rid:i for i,rid in enumerate(self.request_ids)}

    def previous(self,endpoint,age):
        if endpoint not in self.endpoint_position or type(age) is not int or age<0:
            raise ValueError('Invalid historical endpoint or age')
        rid,step=endpoint
        step-=age
        if step<0:return None
        if step==0:return ('first',self.first_position[rid])
        pos=self.endpoint_position.get((rid,step))
        return ('endpoint',pos) if pos is not None else None

    def plan(self,age):
        """One compact reference per endpoint; no vectors returned."""
        return tuple(self.previous(coord,age) for coord in self.coordinates)

    @staticmethod
    def online_previous(step,age,completed):
        if type(step) is not int or type(age) is not int or type(completed) is not int:
            raise ValueError('Online indices must be integers')
        if step<1 or step>=completed or age<0:return None
        result=step-age
        return result if 0<=result<completed else None
