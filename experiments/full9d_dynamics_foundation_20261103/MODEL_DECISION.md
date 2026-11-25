# Model decision gate

The historical sources disagree about the Coriolis convention:

- the older DeepReach physics hash `1974327...a33c` builds Coriolis from the
  effective inertia matrix;
- the identified force-equation implementation retains physical rigid-body
  terms `+mvr` and `-mur`, with no yaw Coriolis moment at `x_G=0`;
- the no-Coriolis step-34 lineage removes both and is only an ablation.

The fresh model must be selected from the original identification equations
and manoeuvre measurements. Smooth capture geometry is not a physics-selection
criterion.

Before selection, resolve the reciprocal added-mass cross derivatives. The
current values give `M23=0.7626` and `M32=0.7614`; a standard kinetic-energy
matrix must be symmetric. The audit reports a symmetric candidate using their
mean, but this is not yet authorization to change the identified plant.

Required next evidence:

1. trace the dimensionalization and signs of `Y_rdot` and `N_vdot` from the
   identification dataset;
2. determine whether the polynomial was fitted after subtracting rigid-body,
   added-mass, or total Coriolis terms;
3. compare both candidate plants against port/starboard turning-circle,
   zig-zag, and free-decay records;
4. select one convention and freeze its equations, constants, units, and hash;
5. then derive the 9D relative drift and Isaacs Hamiltonian from that plant.
