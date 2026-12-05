import openmc
import numpy as np

def TRISOp(radii,materials):
    ''' '''
    spheres=[]
    for i in range(len(radii)):
        sphere=openmc.Sphere(r=radii[i])
        spheres.append(sphere)
    cells=[]
    for i in range(len(spheres)):
        if i==0:
            cell_i=openmc.Cell(fill=materials[i],region=-spheres[i])
        else:
            cell_i=openmc.Cell(fill=materials[i],region=+spheres[i-1]&-spheres[i])
        cells.append(cell_i)
    triso_universe = openmc.Universe(cells=cells)
    return triso_universe

def get_TRISO_centers(inner_graphite_radius,pebble_fueled_radius,TRISO_outer_radius, pf, seed):
    ''' '''
    sph_inner = openmc.Sphere(r=inner_graphite_radius)
    sph_fueled = openmc.Sphere(r=pebble_fueled_radius)
    #min_z = openmc.ZPlane(z0=-pin_height/2)
    #max_z = openmc.ZPlane(z0=pin_height/2)
    #graphite_cyl = openmc.ZCylinder(r=100)
    matrix_reg = +sph_fueled #(+cyl)|(-cyl&+max_z)|(-cyl&-min_z) 
    region = +sph_inner&-sph_fueled #& +min_z & -max_z
    centers = openmc.model.pack_spheres(radius=TRISO_outer_radius,region=region,pf=pf,seed=seed)
    np.save("triso_centers.npy", centers)
    
    return centers

def build_pebble_compact(triso_universe,inner_graphite_radius, pebble_fueled_radius, outer_graphite_radius, TRISO_outer_radius,inner_material,outer_material,lat_shape, centers): 
    ''' '''
    sph_inner = openmc.Sphere(r=inner_graphite_radius)
    sph_fueled = openmc.Sphere(r=pebble_fueled_radius)
    sph_outer = openmc.Sphere(r=outer_graphite_radius)
    inner_graphite_reg = -sph_inner
    outer_graphite_reg = +sph_fueled&-sph_outer 
    region = +sph_inner&-sph_fueled 
    trisos = [openmc.model.TRISO(TRISO_outer_radius, triso_universe, center) for center in centers]
    fuel_pin_cell = openmc.Cell(region=region)
    lower_left, upper_right = fuel_pin_cell.region.bounding_box
    shape = lat_shape
    pitch = (upper_right - lower_left)/shape
    lattice = openmc.model.create_triso_lattice(trisos, lower_left, pitch, shape, outer_material)
    fuel_pin_cell.fill=lattice
    inner_graphite_cell=openmc.Cell(fill=inner_material,region=inner_graphite_reg)
    outer_graphite_cell=openmc.Cell(fill=outer_material,region=outer_graphite_reg)
    fuel_compact = openmc.Universe(cells=[fuel_pin_cell,inner_graphite_cell,outer_graphite_cell])
    return [fuel_pin_cell,fuel_compact]

def remove_pebbles_radial(pebbles, r_peb, r_max, r_min=0.0, axis_xy=(0.0, 0.0),
                          mode='overlap', z_range=None):
    """
    Remove pebbles in the radial band r_min < r < r_max (distance from a vertical axis).

    pebbles : (N,3) array of centers, or a list of openmc.model.TRISO objects (uses .center)
    r_peb   : pebble radius (cm)
    r_max   : outer radius of the band to clear (cm); r_min=0 clears a solid central cylinder
    axis_xy : (x0, y0) of the axis
    mode    : 'center'  -> remove pebbles whose center is inside the band
              'overlap' -> remove any pebble that touches the band (clean, wall-like void)
              'inside'  -> remove only pebbles that lie entirely inside the band
    z_range : optional (zmin, zmax) to limit removal to a height range
    Returns (kept, removed_count)
    """
    centers = np.array([getattr(p, 'center', p) for p in pebbles], dtype=float)
    d = np.hypot(centers[:, 0] - axis_xy[0], centers[:, 1] - axis_xy[1])

    if mode == 'center':
        remove = (d > r_min) & (d < r_max) if r_min > 0 else (d < r_max)
    elif mode == 'overlap':
        remove = (d + r_peb > r_min) & (d - r_peb < r_max)
    elif mode == 'inside':
        remove = (d - r_peb > r_min) & (d + r_peb < r_max)
    else:
        raise ValueError("mode must be 'center', 'overlap' or 'inside'")

    if z_range is not None:
        remove &= (centers[:, 2] >= z_range[0]) & (centers[:, 2] <= z_range[1])

    keep = ~remove
    kept = [p for p, k in zip(pebbles, keep) if k]
    return kept, int(remove.sum())