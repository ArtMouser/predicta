from ladybug_geometry.geometry3d import Point3D
from ladybug_geometry.geometry3d import LineSegment3D
from ladybug_geometry.geometry3d import Face3D
from ladybug_geometry.geometry3d import Vector3D
from ladybug_geometry.geometry3d import Sphere
from ladybug_geometry.geometry3d import Ray3D
from ladybug_geometry.geometry3d import Plane
from ladybug.viewsphere import view_sphere

from ladybug_geometry.intersection3d import intersect_line3d_sphere
from ladybug_geometry.intersection3d import intersect_plane_sphere

from honeybee.room import Room
from honeybee.face import Face
from honeybee.shade import Shade
import honeybee.facetype as facetype
from honeybee.model import Model
from honeybee.boundarycondition import Outdoors

from honeybee_energy.boundarycondition import Adiabatic
from honeybee_energy.programtype import ProgramType
from honeybee_energy.construction.window import WindowConstruction
from honeybee_energy.construction.windowshade import WindowConstructionShade
from honeybee_energy.construction.opaque import OpaqueConstruction
from honeybee_energy.material.opaque import EnergyMaterial
from honeybee_energy.material.shade import EnergyWindowMaterialShade
from honeybee_energy.schedule.ruleset import ScheduleRuleset
from honeybee_energy.properties.room import RoomEnergyProperties
from honeybee_energy.hvac.idealair import IdealAirSystem
from honeybee_energy.properties.model import ModelEnergyProperties
from honeybee_energy.constructionset import ConstructionSet
from honeybee_energy.constructionset import ApertureConstructionSet
from honeybee_energy.constructionset import WallConstructionSet
from honeybee_energy.ventcool.control import VentilationControl
from honeybee_energy.ventcool.opening import VentilationOpening
from honeybee_energy.properties.room import RoomEnergyProperties

import honeybee_energy

import math
import csv
import uuid

def generate_model_from_csv(cur_inputs, cons_set_lib, const_lib, mats_lib, residential_program, residential_schedules_lib, row):

    # Prepare inputs
    cur_inputs = cur_inputs[str(row)]
    residential_program = ProgramType.from_dict(residential_program)


    ### PARAMETERS ###
    # Default Inputs
    width = 3                 # 2 - 16      East-West 
    length = 5                # 2 - 16      North-South
    height = 3                # 2.5 - 5
    rotation = -20            # -45 - 45

    north_wwr = 0.3           # 0 - 1
    west_wwr = 0              # 0 - 1
    south_wwr = 0.5           # 0 - 1
    east_wwr = 0              # 0 - 1

    north_shade_size = 1.5    # 0 - 4
    west_shade_size = 0       # 0 - 4
    south_shade_size = 0      # 0 - 4
    east_shade_size = 0       # 0 - 4

    north_csr = 0.8           # 0 - 1
    west_csr = 0              # 0 - 1
    south_csr = 0.3           # 0 - 1
    east_csr = 0.9            # 0 - 1

    north_adiabatic = 0       # 0 - 1
    west_adiabatic = 1        # 0 - 1
    south_adiabatic = 0.8     # 0 - 1
    east_adiabatic = 0        # 0 - 1

    insulation = 0.04         # 0.02 - 0.06
    glazing_type = 1          # 0 (Single Glazing), 1 (Double Glazing)

    model_name = "model_with_default_settings"

    # Custom Inputs from csv file
    if cur_inputs != None:
        width = round(float(cur_inputs['width']), 3)
        length = round(float(cur_inputs['length']), 3)
        height = round(float(cur_inputs['height']), 3)
        rotation = round(float(cur_inputs['rotation']), 3)
        north_wwr = float(cur_inputs['north_wwr'])
        west_wwr = float(cur_inputs['west_wwr'])
        south_wwr = float(cur_inputs['south_wwr'])
        east_wwr = float(cur_inputs['east_wwr'])
        north_shade_size = round(float(cur_inputs['north_shade_size']), 3)
        west_shade_size = round(float(cur_inputs['west_shade_size']), 3)
        south_shade_size = round(float(cur_inputs['south_shade_size']), 3)
        east_shade_size = round(float(cur_inputs['east_shade_size']), 3)
        north_csr = round(float(cur_inputs['north_csr']), 3)
        west_csr = round(float(cur_inputs['west_csr']), 3)
        south_csr = round(float(cur_inputs['south_csr']), 3)
        east_csr = round(float(cur_inputs['east_csr']), 3)
        north_adiabatic = float(cur_inputs['north_adiabatic'])
        west_adiabatic = float(cur_inputs['west_adiabatic'])
        south_adiabatic = float(cur_inputs['south_adiabatic'])
        east_adiabatic = float(cur_inputs['east_adiabatic'])
        insulation = float(cur_inputs['insulation'])
        glazing_type = float(cur_inputs['glazing_type'])

        #inp_file_name = path_for_csv_inputs.replace("/", "_")
        #inp_file_name = inp_file_name.replace(".", "_")
        #model_name = "model_from_" + inp_file_name + "_raw_" + str(input_row_number)

    # Inputs reorganisation
    wwr = {
        "North": north_wwr,
        "West": west_wwr,
        "South": south_wwr,
        "East": east_wwr
    }
    shade_size = {
        "North": north_shade_size,
        "West": west_shade_size,
        "South": south_shade_size,
        "East": east_shade_size
    }
    csr = {
        "North": north_csr,
        "East": east_csr,
        "South": south_csr,
        "West": west_csr
    }
    adiabatic = {
        "North": north_adiabatic,
        "West": west_adiabatic,
        "South": south_adiabatic,
        "East": east_adiabatic
    }

    lines = {
        "North": [],
        "West": [],
        "South": [],
        "East": []
    }
    faces = {
        "North": [],
        "West": [],
        "South": [],
        "East": [],
    }
    hb_faces = {
        "North": [],
        "West": [],
        "South": [],
        "East": [],
    }
    shades = {
        "North": None,
        "West": None,
        "South": None,
        "East": None
    }
    sky = {
        "North": None,
        "West": None,
        "South": None,
        "East": None
    }

    sky_view = {
        "North": None,
        "West": None,
        "South": None,
        "East": None
    }

    sky_exposure = {
        "North": None,
        "West": None,
        "South": None,
        "East": None
    }

    # Auxiliary variables
    shades_count = 0
    context_count = 0

    side_rot = {
        "North": 0,
        "West": 90,
        "South": 180,
        "East": 270
    }

    # Context dome settings
    dome_rad = 45              # Context dome radius
    dome_num_parallels = 10    # Context dome number of parallels for one direction
    dome_num_meridians = 8     # Context dome number of meridians for one direction


    ### MODEL GEOMETRY ###
    # Vertices
    p_orig = Point3D(0,0,0)
    pSW = Point3D(-width/2 + p_orig.x, -length/2 + p_orig.y, 0 + p_orig.z)
    pSE = Point3D(width/2 + p_orig.x, -length/2 + p_orig.y, 0 + p_orig.z)
    pNE = Point3D(width/2 + p_orig.x, length/2 + p_orig.y, 0 + p_orig.z)
    pNW = Point3D(-width/2 + p_orig.x, length/2 + p_orig.y, 0 + p_orig.z)

    points = {
        "North": [pNE, pNW],
        "West": [pNW, pSW],
        "South": [pSW, pSE],
        "East": [pSE, pNE]
    }

    # Vectors
    vect_z = Vector3D(x=0,y=0,z=height)
    axis_x = Vector3D(x=1,y=0,z=0)
    axis_y = Vector3D(x=0,y=1,z=0)

    # Context dome original Geometry
    dome_p_orig = p_orig.move(vect_z.__mul__(0.5))
    dome = Sphere(dome_p_orig, dome_rad)

    # Base walls lines
    for side in lines:
        if adiabatic[side] <= 0 or adiabatic[side] >= 1:
            lines[side].append(LineSegment3D.from_end_points(p1=points[side][0],p2=points[side][1]))
        else:
            points[side].append(Point3D(points[side][0].x + (points[side][1].x - points[side][0].x) * (adiabatic[side]/2), points[side][0].y + (points[side][1].y - points[side][0].y) * (adiabatic[side]/2)))
            points[side].append(Point3D(points[side][1].x - (points[side][1].x - points[side][0].x) * (adiabatic[side]/2), points[side][1].y - (points[side][1].y - points[side][0].y) * (adiabatic[side]/2)))
            lines[side].append(LineSegment3D.from_end_points(p1=points[side][0],p2=points[side][2]))
            lines[side].append(LineSegment3D.from_end_points(p1=points[side][2],p2=points[side][3]))
            lines[side].append(LineSegment3D.from_end_points(p1=points[side][3],p2=points[side][1]))

    # Walls faces
    for side in faces:
        for line in lines[side]:
            faces[side].append(Face3D.from_extrusion(line_segment=line,extrusion_vector=vect_z))

    # Walls HB faces
    for side in hb_faces:
        if adiabatic[side] == 0:
            hb_faces[side].append(Face(identifier="wall_"+side,geometry=faces[side][0],boundary_condition=Outdoors()))
            if wwr[side]>0 and wwr[side]<1:
                hb_faces[side][0].apertures_by_ratio(ratio=wwr[side])
                for ap in hb_faces[side][0].apertures:
                    ap.is_operable = True
        elif adiabatic[side] == 1:
            hb_faces[side].append(Face(identifier="wall_"+side,geometry=faces[side][0],boundary_condition=Adiabatic()))
        else:
            hb_faces[side].append(Face(identifier="wall_"+side+"_0",geometry=faces[side][0],boundary_condition=Adiabatic()))
            hb_faces[side].append(Face(identifier="wall_"+side+"_1",geometry=faces[side][1],boundary_condition=Outdoors()))
            hb_faces[side].append(Face(identifier="wall_"+side+"_2",geometry=faces[side][2],boundary_condition=Adiabatic()))
            if wwr[side]>0 and wwr[side]<1:
                hb_faces[side][1].apertures_by_ratio(ratio=wwr[side])
                for ap in hb_faces[side][1].apertures:
                    ap.is_operable = True

    # Top face
    face_top = Face3D(boundary=[pNE,pNW,pSW,pSE])
    face_top = face_top.move(vect_z)
    hb_face_top = Face(identifier="ceiling",geometry=face_top,boundary_condition=Adiabatic())
    # Bottom face
    face_bottom = Face3D(boundary=[pSE,pSW,pNW,pNE])
    hb_face_bottom = Face(identifier="floor",geometry=face_bottom,boundary_condition=Adiabatic())

    all_faces = [item for sublist in list(hb_faces.values()) for item in sublist]+[hb_face_top,hb_face_bottom]

    # Shades
    for side in shades:
        if round(shade_size[side],3) > 0:
            s_point1 = points[side][0].duplicate()
            s_point2 = points[side][1].duplicate()
            s_vector1 = Vector3D(x=s_point1.x-s_point2.x, y=s_point1.y-s_point2.y, z=0)
            s_vector1 = s_vector1.normalize()
            s_vector1 = s_vector1.__mul__(math.sqrt((shade_size[side]**2)*2))
            s_vector1 = s_vector1.rotate_xy(math.radians(45))
            s_vector2 = s_vector1.duplicate()
            s_vector2 = s_vector2.rotate_xy(math.radians(90))
            s_point1 = s_point1.move(s_vector1)
            s_point2 = s_point2.move(s_vector2)
            s_face = Face3D(boundary=[points[side][1],points[side][0],s_point1,s_point2])
            s_face = s_face.move(vect_z)
            shades[side] = Shade(identifier="shade_"+side, geometry=s_face)
            shades_count += 1

    # Context
    for side in sky:
        if csr[side] > 0 and csr[side] < 1:
            sky_points = []
            context_faces = []
            h = (csr[side] * (((dome_rad**2)*(4*math.pi))/2)) / (dome_rad * (2*math.pi))
            ang = 90-math.degrees(math.acos(h/dome_rad))
            num_sides = math.ceil(ang / (90/dome_num_parallels))
            for x in range(num_sides+1):
                cur_ang = x*(ang/num_sides)
                vec = axis_y.rotate(axis_x, math.radians(cur_ang))
                int_p = intersect_line3d_sphere(Ray3D(dome_p_orig, vec),dome)
                int_c = intersect_plane_sphere(Plane(o=int_p[0]),dome)
                cur_points = []
                for y in range(dome_num_meridians+1):
                    cur_point = int_c[0]
                    cur_vec = axis_y.rotate_xy(math.radians(side_rot[side]+y*(90/dome_num_meridians)-45+rotation))
                    cur_vec = cur_vec.__mul__(int_c[2])
                    cur_point = cur_point.move(cur_vec)
                    cur_points.append(cur_point)
                sky_points.append(cur_points)
            for x in range(num_sides):
                for y in range(dome_num_meridians):
                    if x == 0:
                        context_faces.append(Shade(identifier="context"+side+"_"+str(context_count), geometry=Face3D(boundary=[Point3D(sky_points[x][y].x,sky_points[x][y].y,0),Point3D(sky_points[x][y+1].x,sky_points[x][y+1].y,0),sky_points[x][y+1],sky_points[x][y]])))
                        context_count += 1
                    context_faces.append(Shade(identifier="context"+side+"_"+str(context_count), geometry=Face3D(boundary=[sky_points[x][y],sky_points[x][y+1],sky_points[x+1][y+1],sky_points[x+1][y]])))
                    context_count += 1
            sky[side] = context_faces.copy()


    ### MODEL ENERGY PROPERTIES ###
    wall_mat01 = EnergyMaterial.from_dict(mats_lib["IS_5280_Cement_Mortar_2cm"])
    wall_mat02 = EnergyMaterial.from_dict(mats_lib["IS_5280_ConcBlck_20cm"])
    wall_mat03 = EnergyMaterial.from_dict(mats_lib["IS_5280_Lime-Cement_Mortar_1.5cm"])
    wall_insulation = EnergyMaterial.from_dict(mats_lib["IS_5280_Ins_2.5cm"])
    if insulation > 0:
        wall_insulation.thickness = insulation
        wall_insulation.identifier = wall_insulation.display_name = "IS_5280_Ins_" +  str(insulation) + "m"
        walls_construction = OpaqueConstruction("Wall Structure + " + str(insulation) + "m Insulation", materials=[wall_mat01, wall_insulation, wall_mat02, wall_mat03])
    elif insulation == 0:
        walls_construction = OpaqueConstruction("Wall Structure No Insulation", materials=[wall_mat01, wall_mat02, wall_mat03])

    mat_tris = EnergyWindowMaterialShade.from_dict(mats_lib["IS_5280_Tris_New"])
    schedule_tris = ScheduleRuleset.from_dict(residential_schedules_lib["Is_5280_TrisSchd_A_B"])
    const_single_glazing = WindowConstruction.from_dict(const_lib["IS_5280_WindowReference_Const"])
    const_double_glazing = WindowConstruction.from_dict(const_lib["IS_5280_LowE_Clear_G3_WindowReference_Const"])
    if glazing_type == 0:
        windows_construction = WindowConstructionShade("Single glazing + Shades", const_single_glazing, mat_tris, shade_location="Exterior", schedule=schedule_tris)
    if glazing_type == 1:
        windows_construction = WindowConstructionShade("Double Glazing + Shades", const_double_glazing, mat_tris, shade_location="Exterior", schedule=schedule_tris)

    aperture_construction_set = ApertureConstructionSet(window_construction=windows_construction, operable_construction=windows_construction)
    wall_construction_set = WallConstructionSet(exterior_construction=walls_construction)
    zone_construction_set = ConstructionSet("zone_construction_set", wall_set=wall_construction_set, aperture_set=aperture_construction_set)


    ### HB ROOM with properties ###
    hb_zone = Room(identifier="Zone",faces=all_faces)
    if shades_count > 0: hb_zone.add_outdoor_shades(filter(None,shades.values()))
    hb_zone.rotate_xy(angle=rotation,origin=p_orig)

    hb_zone.properties.energy.program_type = residential_program
    hb_zone.properties.energy.construction_set = zone_construction_set
    hb_zone.properties.energy.absolute_infiltration_ach(1, 1)


    ### HB ROOM FOR EUI ###
    hb_zone_eui = hb_zone.duplicate()


    ### HB ROOM VENTILATION PROPERTIES ###
    min_in_temp_ = 23
    max_in_temp_ = 100
    min_out_temp_ = -100
    max_out_temp_ = 30
    delta_temp_ = -100

    fract_area_oper = 1
    fract_height_oper = 1
    discharge_coeff = 0.65

    vent_cntrl = VentilationControl(min_in_temp_, max_in_temp_, min_out_temp_, max_out_temp_, delta_temp_)
    hb_zone.properties.energy.window_vent_control = vent_cntrl
    vent_open = VentilationOpening(fract_area_oper, fract_height_oper, discharge_coeff)
    vent_open.wind_cross_vent = False
    vent_aps = hb_zone.properties.energy.assign_ventilation_opening(vent_open)


    ### HB MODEL ###
    model_identifier = "ta_model_row_" + str(row) + "_insulation_" + str(insulation) + "_glazing_type_" + str(glazing_type) + "_" + str(uuid.uuid4())
    #model_identifier = "ta_model"
    if context_count > 0:
        context = filter(None,sky.values())
        context = [item for sublist in context for item in sublist]
        hb_model_ta = Model(identifier=model_identifier, rooms=[hb_zone], orphaned_shades=context)
    else: hb_model_ta = Model(identifier=model_identifier, rooms=[hb_zone])


    ### MODEL CHECK ###
    check_room = 0
    check_zone = 0
    if check_room:
        print(hb_zone.check_non_zero())
        print(hb_zone.check_planar())
        print(hb_zone.check_self_intersecting())
        print(hb_zone.check_solid(angle_tolerance=0.01))
        print(hb_zone.check_sub_faces_valid(angle_tolerance=0.01))
        print(hb_zone.check_sub_faces_overlapping())
    if check_zone:
        print(hb_model_ta.check_all())


    all_shades = [shades[side].geometry for side in shades if shades[side]]
    for side in shades:
        if sky[side]:
            for shade in sky[side]:
                all_shades.append(shade.geometry)
        for face in faces[side]:
            all_shades.append(face.rotate_xy(angle=math.radians(rotation),origin=p_orig))

    ### SKY CALCULATION COMMON FUNCTIONS ###
    def reMap(value, maxInput, minInput, maxOutput, minOutput):
        value = maxInput if value > maxInput else value
        value = minInput if value < minInput else value
        inputSpan = maxInput - minInput
        outputSpan = maxOutput - minOutput
        scaledThrust = float(value - minInput) / float(inputSpan)
        return minOutput + (scaledThrust * outputSpan)

    def intersect_faces_rays(faces, point, vectors):
        int_list = []
        angles = []
        for vec in vectors:
            ray = Ray3D(point, vec)
            angles.append(vec.angle(Vector3D(0,0,1)))
            intersections = 0
            for face in faces:
                if face.intersect_line_ray(ray):
                    intersections = 1
                    int_list.append(0)
                    break
            if intersections == 0:
                int_list.append(1)
        return int_list, angles

    ### CALCULATE SKY EXPOSURE ###
    def calculate_sky_exposure(aperture, context):
        resolution = 1
        offset_dist = 0.01
        study_point = aperture.center
        normal = aperture.normal
        study_point = study_point.move(normal * offset_dist)
        patch_mesh, view_vecs = view_sphere.dome_patches(resolution)
        vec_filtered = []
        cont_filtered = []
        for vec in view_vecs:
            if vec.angle(normal) <= 90: vec_filtered.append(vec)
        for face in context:
            ver_count = 0
            for ver in face.vertices:
                if Vector3D(ver.x - aperture.center.x, ver.y - aperture.center.y, ver.z - aperture.center.z).angle(normal) <= 90:
                    ver_count += 1
            if ver_count > 0: cont_filtered.append(face)
        patch_wghts = view_sphere.dome_patch_weights(resolution)
        int_list, angles = intersect_faces_rays(cont_filtered, study_point, vec_filtered)
        vec_count = len(view_vecs)
        weight_result = sum(r * w for r, w in zip(int_list, patch_wghts))
        return weight_result * 100 / vec_count

    def side_sky_exposure(walls, shades):
        sky_exposure = []
        wall_apertures_area = []
        for wall in walls:
            if not isinstance(wall.boundary_condition, Outdoors):
                continue
            studied_geometry = []
            if not wall.apertures:
                studied_geometry.append(wall)
            else:
                for aperture in wall.apertures:
                    studied_geometry.append(aperture)
            apertures_exposure = []
            apertures_area = []
            for aperture in studied_geometry:
                apertures_exposure.append(calculate_sky_exposure(aperture, shades + [aperture.geometry]))
                apertures_area.append(aperture.area)
            total_wall_apertures_area = sum(apertures_area)
            total_wall_apertures_exposure = sum([apertures_exposure[i] * (apertures_area[i] / total_wall_apertures_area) for i in range(len(apertures_area))])
            sky_exposure.append(reMap(total_wall_apertures_exposure, 50, 0, 100, 0))
            wall_apertures_area.append(total_wall_apertures_area)
        if not sky_exposure: return 0
        else:
            sky_exposure = sum(sky_exposure) / len(sky_exposure)
            return sky_exposure

    for side in sky_exposure:
        sky_exposure[side] = side_sky_exposure(hb_faces[side], all_shades)


    ### CALCULATE SKY VIEW ###
    def calculate_sky_view(aperture, context):
        resolution = 1
        offset_dist = 0.01
        study_point = aperture.center
        normal = aperture.normal
        study_point = study_point.move(normal * offset_dist)
        patch_mesh, view_vecs = view_sphere.dome_patches(resolution)
        vec_filtered = []
        cont_filtered = []
        for vec in view_vecs:
            if vec.angle(normal) <= 90: vec_filtered.append(vec)
        for face in context:
            ver_count = 0
            for ver in face.vertices:
                if Vector3D(ver.x - aperture.center.x, ver.y - aperture.center.y, ver.z - aperture.center.z).angle(normal) <= 90:
                    ver_count += 1
            if ver_count > 0: cont_filtered.append(face)
        patch_wghts = view_sphere.dome_patch_weights(resolution)
        int_list, angles = intersect_faces_rays(cont_filtered, study_point, vec_filtered)
        vec_count = len(view_vecs)
        w_res = (ival * 2 * math.cos(ang) for ival, ang in zip(int_list, angles))
        weight_result = sum(r * w for r, w in zip(w_res, patch_wghts))
        return weight_result * 100 / vec_count

    def side_sky_view(walls, shades):
        sky_view = []
        wall_apertures_area = []
        for wall in walls:
            if not isinstance(wall.boundary_condition, Outdoors):
                continue
            studied_geometry = []
            if not wall.apertures:
                studied_geometry.append(wall)
            else:
                for aperture in wall.apertures:
                    studied_geometry.append(aperture)
            apertures_exposure = []
            apertures_area = []
            for aperture in studied_geometry:
                apertures_exposure.append(calculate_sky_view(aperture, shades + [aperture.geometry]))
                apertures_area.append(aperture.area)
            total_wall_apertures_area = sum(apertures_area)
            total_wall_apertures_exposure = sum([apertures_exposure[i] * (apertures_area[i] / total_wall_apertures_area) for i in range(len(apertures_area))])
            sky_view.append(reMap(total_wall_apertures_exposure, 50, 0, 100, 0))
            wall_apertures_area.append(total_wall_apertures_area)
        if not sky_view: return 0
        else:
            sky_view = sum(sky_view) / len(sky_view)
            return sky_view

    for side in sky_view:
        sky_view[side] = side_sky_view(hb_faces[side], all_shades)

    inputs = [width, length, height, rotation, 
              north_wwr, west_wwr, south_wwr, east_wwr, 
              north_shade_size, west_shade_size, south_shade_size, east_shade_size, 
              north_csr, west_csr, south_csr, east_csr,
              sky_exposure["North"], sky_exposure["West"], sky_exposure["South"], sky_exposure["East"],
              sky_view["North"], sky_view["West"], sky_view["South"], sky_view["East"],
              north_adiabatic, west_adiabatic, south_adiabatic, east_adiabatic,
              insulation, glazing_type]

    ### CREATE EUI MODEL ###
    hb_zone_eui.properties.energy.add_default_ideal_air()
    ideal_air_with_schedule = hb_zone_eui.properties.energy.hvac.duplicate()
    ideal_air_with_schedule.heating_availability = ScheduleRuleset.from_dict(residential_schedules_lib["Is_5280_HeatingSch_A_B"])
    ideal_air_with_schedule.cooling_availability = ScheduleRuleset.from_dict(residential_schedules_lib["Is_5280_CoolingSch_A_B"])
    hb_zone_eui.properties.energy.hvac = ideal_air_with_schedule
    for face in hb_zone_eui.faces:
        for ap in face.apertures:
            ap.is_operable = False
    model_identifier = "eui_model_row_" + str(row) + "_insulation_" + str(insulation) + "_glazing_type_" + str(glazing_type) + "_" + str(uuid.uuid4())
    #model_identifier = "eui_model"
    if context_count > 0:
        hb_model_eui = Model(identifier=model_identifier, rooms=[hb_zone_eui], orphaned_shades=context)
    else: hb_model_eui = Model(identifier=model_identifier, rooms=[hb_zone_eui])

    ### MODEL OUTPUT ###
    #hb_model_eui.to_hbjson(name=hb_model_eui.identifier,folder='./outputs/models/')
    #hb_model_ta.to_hbjson(name=hb_model_ta.identifier,folder='./outputs/models/')
    return inputs, hb_model_eui, hb_model_ta