import sys, math, pygame, csv, os, colorsys, random
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GL.shaders import compileShader, compileProgram
import numpy as np
import glm 


#shader scenes
scene_vertex_shader = """
#version 330 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

out vec3 Normal;
out vec3 FragPos;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main(){
    vec4 worldPos = model * vec4(inPos, 1.0);
    FragPos = worldPos.xyz;
    Normal = mat3(transpose(inverse(model))) * inNormal;
    gl_Position = projection * view * worldPos;
}
"""

scene_fragment_shader = """
#version 330 core
in vec3 Normal;
in vec3 FragPos;
out vec4 finalColor;

uniform vec3 objectColor;
uniform vec3 lightPos;
uniform vec3 viewPos;
uniform vec3 lightColor;

void main(){
    float ambientStrength = 0.1;
    vec3 ambient = ambientStrength * lightColor;

    vec3 norm = normalize(Normal);
    vec3 lightDir = normalize(lightPos - FragPos);
    float diff = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = diff * lightColor;

    float specularStrength = 0.5;
    vec3 viewDir = normalize(viewPos - FragPos);
    vec3 reflectDir = reflect(-lightDir, norm);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32.0);
    vec3 specular = specularStrength * spec * lightColor;

    vec3 result = (ambient + diffuse + specular) * objectColor;
    finalColor = vec4(result, 1.0);
}
"""

quad_vertex_shader = """
#version 330 core
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 texCoord;
out vec2 TexCoord;
void main(){
    TexCoord = texCoord;
    gl_Position = vec4(position, 0.0, 1.0);
}
"""

quad_fragment_shader = """
#version 330 core
in vec2 TexCoord;
out vec4 FragColor;

uniform samplerCube cubeMap;
uniform float morphFactor; 
uniform mat4 invProjection;
uniform mat4 invView;
uniform vec2 resolution;
uniform bool dopplerEnabled; 
uniform bool beamingEnabled; 
uniform vec3 cameraDir;      

vec3 applyAberration(vec3 dir, float v, vec3 motionDir) {
    float cosThetaPrime = clamp(dot(dir, motionDir), -1.0, 1.0);
    float thetaPrime = acos(cosThetaPrime);

    float factor = sqrt((1.0 + v) / (1.0 - v));
    float theta = 2.0 * atan(tan(thetaPrime / 2.0) * factor);

    vec3 axis = cross(motionDir, dir);
    float axisLen = length(axis);
    if (axisLen < 0.0001) {
        return dir; 
    }
    axis = axis / axisLen;

    float c = cos(theta);
    float s = sin(theta);
    return motionDir * c + cross(axis, motionDir) * s;
}

void main(){
    vec2 ndc = (gl_FragCoord.xy / resolution) * 2.0 - 1.0;
    vec4 clipPos = vec4(ndc, 1.0, 1.0);
    vec4 viewPos = invProjection * clipPos;
    viewPos /= viewPos.w;
    vec3 rayDirView = normalize(viewPos.xyz);

    vec4 worldDir4 = invView * vec4(rayDirView, 0.0);
    vec3 worldDir = normalize(worldDir4.xyz);

    vec3 sampleDir = (morphFactor > 0.0001) ? applyAberration(worldDir, morphFactor, normalize(cameraDir)) : worldDir;
    
    vec3 color = texture(cubeMap, sampleDir).rgb;
    
    vec3 bgColor = vec3(1.0, 1.0, 1.0);
    if(dopplerEnabled && distance(color, bgColor) > 0.05) {
        float cosThetaPrime = dot(normalize(worldDir), normalize(cameraDir));
        float gamma = 1.0 / sqrt(1.0 - morphFactor * morphFactor);
        
        float waveFactor = gamma * (1.0 - morphFactor * cosThetaPrime);
        color.r = clamp(color.r * waveFactor, 0.0, 1.0);
        color.b = clamp(color.b / waveFactor, 0.0, 1.0);
    }
    
    if (beamingEnabled && morphFactor > 0.0001) {
        float v = morphFactor;
        float cosThetaPrime = dot(normalize(worldDir), normalize(cameraDir));
        float gamma = 1.0 / sqrt(1.0 - v*v);
        
        float D = 1.0 / (gamma * (1.0 - v*cosThetaPrime));
        float beamFactor = D * D * D * D;
        color.rgb *= beamFactor;
    }
    
    // tone mapping
    color.rgb = log(1.0 + color.rgb) / log(2.0);
    color.rgb = clamp(color.rgb, 0.0, 1.0);
    FragColor = vec4(color, 1.0);
}
"""

#shaders
def create_shader_program(vertex_src, fragment_src):
    return compileProgram(
        compileShader(vertex_src, GL_VERTEX_SHADER),
        compileShader(fragment_src, GL_FRAGMENT_SHADER)
    )

def create_cube():
    vertices = np.array([
        -0.5, -0.5, -0.5,   0, 0, -1,
         0.5, -0.5, -0.5,   0, 0, -1,
         0.5,  0.5, -0.5,   0, 0, -1,
         0.5,  0.5, -0.5,   0, 0, -1,
        -0.5,  0.5, -0.5,   0, 0, -1,
        -0.5, -0.5, -0.5,   0, 0, -1,
        -0.5, -0.5,  0.5,   0, 0, 1,
         0.5, -0.5,  0.5,   0, 0, 1,
         0.5,  0.5,  0.5,   0, 0, 1,
         0.5,  0.5,  0.5,   0, 0, 1,
        -0.5,  0.5,  0.5,   0, 0, 1,
        -0.5, -0.5,  0.5,   0, 0, 1,
        -0.5,  0.5,  0.5,  -1, 0, 0,
        -0.5,  0.5, -0.5,  -1, 0, 0,
        -0.5, -0.5, -0.5,  -1, 0, 0,
        -0.5, -0.5, -0.5,  -1, 0, 0,
        -0.5, -0.5,  0.5,  -1, 0, 0,
        -0.5,  0.5,  0.5,  -1, 0, 0,
         0.5,  0.5,  0.5,   1, 0, 0,
         0.5,  0.5, -0.5,   1, 0, 0,
         0.5, -0.5, -0.5,   1, 0, 0,
         0.5, -0.5, -0.5,   1, 0, 0,
         0.5, -0.5,  0.5,   1, 0, 0,
         0.5,  0.5,  0.5,   1, 0, 0,
        -0.5, -0.5, -0.5,   0, -1, 0,
         0.5, -0.5, -0.5,   0, -1, 0,
         0.5, -0.5,  0.5,   0, -1, 0,
         0.5, -0.5,  0.5,   0, -1, 0,
        -0.5, -0.5,  0.5,   0, -1, 0,
        -0.5, -0.5, -0.5,   0, -1, 0,
        -0.5,  0.5, -0.5,   0, 1, 0,
         0.5,  0.5, -0.5,   0, 1, 0,
         0.5,  0.5,  0.5,   0, 1, 0,
         0.5,  0.5,  0.5,   0, 1, 0,
        -0.5,  0.5,  0.5,   0, 1, 0,
        -0.5,  0.5, -0.5,   0, 1, 0,
    ], dtype=np.float32)
    return vertices

def create_cube_VAO():
    vertices = create_cube()
    vao = glGenVertexArrays(1)
    vbo = glGenBuffers(1)
    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * vertices.itemsize, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * vertices.itemsize, ctypes.c_void_p(3 * vertices.itemsize))
    glEnableVertexAttribArray(1)
    glBindVertexArray(0)
    return vao, len(vertices) // 6

def create_cubemap_fbo(size):
    cubemap = glGenTextures(1)
    glBindTexture(GL_TEXTURE_CUBE_MAP, cubemap)
    for i in range(6):
        glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_RGBA, size, size, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, None)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE)

    fbo = glGenFramebuffers(1)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo)
    rbo = glGenRenderbuffers(1)
    glBindRenderbuffer(GL_RENDERBUFFER, rbo)
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, size, size)
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo)
    if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
        print("Framebuffer not complete!")
    glBindFramebuffer(GL_FRAMEBUFFER, 0)
    return fbo, cubemap

#define maps
def generate_map_1():
    # pillars for 360 map
    matrices = []
    colors = []
    angles_deg = range(0, 360, 30)
    R = 50.0
    
    for angle in angles_deg:
        rad = math.radians(angle)
        x = R * math.cos(rad)
        y = 0.0
        z = R * math.sin(rad)
        
        m = glm.translate(glm.mat4(1.0), glm.vec3(x, y, z))
        m = glm.scale(m, glm.vec3(2.0, 50.0, 2.0))
        matrices.append(m)
        
        r, g, b = colorsys.hsv_to_rgb(angle / 360.0, 1.0, 1.0)
        if angle == 0:
            r, g, b = 1.0, 1.0, 1.0
            
        colors.append(glm.vec3(r, g, b))
        
    return matrices, colors

def generate_map_2():
    # floor and wall
    matrices = []
    colors = []
    
    for x in range(-100, 101, 10):
        for z in range(-100, 101, 10):
            m = glm.translate(glm.mat4(1.0), glm.vec3(x, -10.0, z))
            m = glm.scale(m, glm.vec3(9.9, 0.1, 9.9)) 
            matrices.append(m)
            colors.append(glm.vec3(0.0, 1.0, 0.0)) 
            
    for x in range(-100, 101, 10):
        for y in range(-10, 101, 10):
            m = glm.translate(glm.mat4(1.0), glm.vec3(x, y, -50.0))
            m = glm.scale(m, glm.vec3(9.9, 9.9, 0.1)) 
            matrices.append(m)
            colors.append(glm.vec3(0.0, 1.0, 1.0)) 
            
    return matrices, colors

def generate_map_3():
    # starfield
    matrices = []
    colors = []
    random.seed(42)
    
    for _ in range(1500):
        u = random.uniform(0, 1)
        v = random.uniform(0, 1)
        theta = 2 * math.pi * u
        phi = math.acos(2 * v - 1)
        r = random.uniform(10.0, 200.0) 
        
        x = r * math.sin(phi) * math.cos(theta)
        y = r * math.sin(phi) * math.sin(theta)
        z = r * math.cos(phi)
        
        m = glm.translate(glm.mat4(1.0), glm.vec3(x, y, z))
        m = glm.scale(m, glm.vec3(0.5, 0.5, 0.5)) 
        matrices.append(m)
        colors.append(glm.vec3(1.0, 1.0, 1.0)) 
        
    return matrices, colors

# Rednering scene
def render_scene(scene_prog, object_colors, lightPos, viewPos, lightColor,
                 cube_vao, cube_count, model_matrices, view, projection, speed_value, is_wireframe=False):
    glUseProgram(scene_prog)
    obj_col_loc   = glGetUniformLocation(scene_prog, "objectColor")
    light_pos_loc = glGetUniformLocation(scene_prog, "lightPos")
    view_pos_loc  = glGetUniformLocation(scene_prog, "viewPos")
    light_col_loc = glGetUniformLocation(scene_prog, "lightColor")
    cam_pos_loc   = glGetUniformLocation(scene_prog, "cameraPos")
    speed_loc     = glGetUniformLocation(scene_prog, "speed")

    glUniform3fv(light_pos_loc, 1, glm.value_ptr(lightPos))
    glUniform3fv(view_pos_loc, 1, glm.value_ptr(viewPos))
    glUniform3fv(light_col_loc, 1, glm.value_ptr(lightColor))
    glUniform3fv(cam_pos_loc, 1, glm.value_ptr(viewPos))
    glUniform1f(speed_loc, speed_value)

    view_loc = glGetUniformLocation(scene_prog, "view")
    proj_loc = glGetUniformLocation(scene_prog, "projection")
    glUniformMatrix4fv(view_loc, 1, GL_FALSE, glm.value_ptr(view))
    glUniformMatrix4fv(proj_loc, 1, GL_FALSE, glm.value_ptr(projection))
    model_loc = glGetUniformLocation(scene_prog, "model")

    if is_wireframe:
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)

    glBindVertexArray(cube_vao)
    for m, c in zip(model_matrices, object_colors):
        glUniform3fv(obj_col_loc, 1, glm.value_ptr(c))
        glUniformMatrix4fv(model_loc, 1, GL_FALSE, glm.value_ptr(m))
        glDrawArrays(GL_TRIANGLES, 0, cube_count)
    glBindVertexArray(0)
    
    if is_wireframe:
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

#main fnc
def main():
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
    screen_size = (1280, 720)
    pygame.display.set_mode(screen_size, DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Visual Special Relativity Simulator")
    glEnable(GL_MULTISAMPLE)
    glEnable(GL_DEPTH_TEST)

    scene_prog = create_shader_program(scene_vertex_shader, scene_fragment_shader)
    quad_prog  = create_shader_program(quad_vertex_shader, quad_fragment_shader)

    cubemap_size = 1024
    fbo, cubemap_tex = create_cubemap_fbo(cubemap_size)
    cubemap_projection = glm.perspective(glm.radians(90.0), 1.0, 0.1, 1000.0)

    cubemap_faces = [
        {"target": glm.vec3( 1, 0, 0), "up": glm.vec3(0,-1,0)},
        {"target": glm.vec3(-1, 0, 0), "up": glm.vec3(0,-1,0)},
        {"target": glm.vec3( 0, 1, 0), "up": glm.vec3(0, 0, 1)},
        {"target": glm.vec3( 0,-1, 0), "up": glm.vec3(0, 0,-1)},
        {"target": glm.vec3( 0, 0, 1), "up": glm.vec3(0,-1,0)},
        {"target": glm.vec3( 0, 0,-1), "up": glm.vec3(0,-1,0)},
    ]

    quad_vertices = np.array([
        -1, -1,  0, 0,
         1, -1,  1, 0,
         1,  1,  1, 1,
        -1,  1,  0, 1,
    ], dtype=np.float32)
    quad_indices = np.array([0,1,2, 2,3,0], dtype=np.uint32)
    quad_vao = glGenVertexArrays(1)
    quad_vbo = glGenBuffers(1)
    quad_ebo = glGenBuffers(1)
    glBindVertexArray(quad_vao)
    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo)
    glBufferData(GL_ARRAY_BUFFER, quad_vertices.nbytes, quad_vertices, GL_STATIC_DRAW)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, quad_ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, quad_indices.nbytes, quad_indices, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * quad_vertices.itemsize, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * quad_vertices.itemsize, ctypes.c_void_p(2 * quad_vertices.itemsize))
    glEnableVertexAttribArray(1)
    glBindVertexArray(0)

    cube_vao, cube_count = create_cube_VAO()

    #intial map setip
    current_map = 1
    model_matrices, object_colors = generate_map_1()

    lightColor  = glm.vec3(1.0, 1.0, 1.0)
    lightPos    = glm.vec3(0.0, 50.0, 0.0)

    camera_pos   = glm.vec3(0, 0, 0)
    camera_front = glm.vec3(1, 0, 0)
    camera_up    = glm.vec3(0, 1, 0)
    yaw, pitch   = 0.0, 0.0
    morph_factor  = 0.0
    doppler_enabled = False
    beaming_enabled = False

    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    main_projection = glm.perspective(glm.radians(45.0), screen_size[0] / screen_size[1], 0.1, 1000.0)
    font = pygame.font.SysFont(None, 36)
    clock = pygame.time.Clock()
    running = True

    while running:
        dt = clock.tick(60)
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == MOUSEMOTION:
                rel_x, rel_y = event.rel
                sensitivity = 0.3
                yaw   += rel_x * sensitivity
                pitch -= rel_y * sensitivity
                pitch = max(-89.0, min(89.0, pitch))
                radYaw = math.radians(yaw)
                radPitch = math.radians(pitch)
                camera_front.x = math.cos(radYaw) * math.cos(radPitch)
                camera_front.y = math.sin(radPitch)
                camera_front.z = math.sin(radYaw) * math.cos(radPitch)
                camera_front = glm.normalize(camera_front)
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                if event.key == K_t:
                    doppler_enabled = not doppler_enabled
                if event.key == K_b: 
                    beaming_enabled = not beaming_enabled
                
                if event.key == K_m:
                    current_map += 1
                    if current_map > 3:
                        current_map = 1
                        
                    if current_map == 1:
                        model_matrices, object_colors = generate_map_1()
                    elif current_map == 2:
                        model_matrices, object_colors = generate_map_2()
                    elif current_map == 3:
                        model_matrices, object_colors = generate_map_3()
                
                if event.key == K_p:
                    v = morph_factor
                    csv_filename = "aberration_data.csv"
                    file_exists = os.path.isfile(csv_filename)
                    
                    print(f"saving aberration data for v={v}...")
                    test_angles_deg = range(0, 360, 30)
                    
                    with open(csv_filename, mode='a', newline='') as file:
                        writer = csv.writer(file)
                        if not file_exists:
                            writer.writerow(["Velocity (v/c)", "Rest Angle (deg)", "Observed Angle (deg)"])
                        else:
                            writer.writerow([]) 
                            
                        for theta_deg in test_angles_deg:
                            theta_rad = math.radians(theta_deg)
                            
                            y = math.sin(theta_rad) * math.sqrt(1 - v**2)
                            x = math.cos(theta_rad) + v
                            theta_prime_rad = math.atan2(y, x)
                            theta_prime_deg = math.degrees(theta_prime_rad)
                            
                            if theta_prime_deg < 0:
                                theta_prime_deg += 360.0
                                
                            writer.writerow([f"{v:.2f}", theta_deg, f"{theta_prime_deg:.4f}"])
                            
                    print("done")
                    
                if event.key == K_g:
                    v = morph_factor
                    csv_filename = "aberration_data.csv"
                    print(f"saving doppler data for v={v}...")
                    
                    if v == 0.0:
                        S_0 = 1.0
                        S_90 = 1.0
                        theta_zero_deg = 90.0 
                        S_zero_verify = 1.0
                    else:
                        gamma_inv = math.sqrt(1.0 - v**2) 
                        S_0 = gamma_inv / (1.0 - v * math.cos(0.0))
                        S_90 = gamma_inv / (1.0 - v * math.cos(math.radians(90.0)))
                        
                        cos_theta_zero = (1.0 - gamma_inv) / v
                        theta_zero_rad = math.acos(cos_theta_zero)
                        theta_zero_deg = math.degrees(theta_zero_rad)
                        S_zero_verify = gamma_inv / (1.0 - v * math.cos(theta_zero_rad))
                        
                    print(f"S(0): {S_0:.4f}, S(90): {S_90:.4f}, Zero-Doppler: {theta_zero_deg:.4f}")
                    
                    with open(csv_filename, mode='a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow([])
                        writer.writerow(["Velocity (v/c)", "Measurement", "Value"])
                        writer.writerow([f"{v:.2f}", "S at 0 deg", f"{S_0:.4f}"])
                        writer.writerow([f"{v:.2f}", "S at 90 deg", f"{S_90:.4f}"])
                        writer.writerow([f"{v:.2f}", "Zero-Doppler Angle (deg)", f"{theta_zero_deg:.4f}"])
                        writer.writerow([f"{v:.2f}", "S at Zero-Doppler", f"{S_zero_verify:.4f}"])
                        
                    print("done")

        keys = pygame.key.get_pressed()
        if keys[K_UP]:
            morph_factor = min(0.99, morph_factor + 0.01)
        if keys[K_DOWN]:
            morph_factor = max(0.0, morph_factor - 0.01)
        camera_speed = 0.1
        right = glm.normalize(glm.cross(camera_front, glm.vec3(0,1,0)))
        if keys[K_w]:
            camera_pos += camera_speed * camera_front
        if keys[K_s]:
            camera_pos -= camera_speed * camera_front
        if keys[K_a]:
            camera_pos -= camera_speed * right
        if keys[K_d]:
            camera_pos += camera_speed * right

        pygame.display.set_caption(f"Map {current_map} | Visual Special Relativity Simulator - Speed: {morph_factor:.2f} c | Doppler: {'On' if doppler_enabled else 'Off'} | Beaming: {'On' if beaming_enabled else 'Off'}")

        # rendering cubemap
        glViewport(0, 0, cubemap_size, cubemap_size)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        glClearColor(0.0, 0.0, 0.0, 1.0) 
        glEnable(GL_DEPTH_TEST)
        
        is_wire = (current_map == 2)
        
        for i, face in enumerate(cubemap_faces):
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                   GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, cubemap_tex, 0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            face_view = glm.lookAt(camera_pos, camera_pos + face["target"], face["up"])
            glUseProgram(scene_prog)
            view_loc = glGetUniformLocation(scene_prog, "view")
            glUniformMatrix4fv(view_loc, 1, GL_FALSE, glm.value_ptr(face_view))
            cam_pos_loc = glGetUniformLocation(scene_prog, "cameraPos")
            glUniform3fv(cam_pos_loc, 1, glm.value_ptr(camera_pos))
            speed_loc = glGetUniformLocation(scene_prog, "speed")
            glUniform1f(speed_loc, morph_factor)
            render_scene(scene_prog, object_colors, lightPos, camera_pos, lightColor,
                         cube_vao, cube_count, model_matrices, face_view, cubemap_projection, morph_factor, is_wireframe=is_wire)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

        
        glViewport(0, 0, screen_size[0], screen_size[1])
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(quad_prog)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_CUBE_MAP, cubemap_tex)
        glUniform1i(glGetUniformLocation(quad_prog, "cubeMap"), 0)
        glUniform1f(glGetUniformLocation(quad_prog, "morphFactor"), morph_factor)
        glUniform2f(glGetUniformLocation(quad_prog, "resolution"), screen_size[0], screen_size[1])
        glUniform3fv(glGetUniformLocation(quad_prog, "cameraDir"), 1, glm.value_ptr(camera_front))
        glUniform1i(glGetUniformLocation(quad_prog, "dopplerEnabled"), int(doppler_enabled))
        glUniform1i(glGetUniformLocation(quad_prog, "beamingEnabled"), int(beaming_enabled)) 
        main_view = glm.lookAt(camera_pos, camera_pos + camera_front, camera_up)
        invProj = glm.inverse(main_projection)
        invView = glm.inverse(main_view)
        glUniformMatrix4fv(glGetUniformLocation(quad_prog, "invProjection"), 1, GL_FALSE, glm.value_ptr(invProj))
        glUniformMatrix4fv(glGetUniformLocation(quad_prog, "invView"), 1, GL_FALSE, glm.value_ptr(invView))
        glBindVertexArray(quad_vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

        pygame.display.flip()

        screen_surface = pygame.display.get_surface()
        overlay = pygame.Surface(screen_size, SRCALPHA)
        overlay = overlay.convert_alpha()
        speed_text = font.render(f"Map {current_map} | Speed: {morph_factor:.2f} c | Doppler: {'On' if doppler_enabled else 'Off'} | Beaming: {'On' if beaming_enabled else 'Off'}", True, (255,255,255))
        overlay.blit(speed_text, (10, 10))
        screen_surface.blit(overlay, (0, 0))

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()