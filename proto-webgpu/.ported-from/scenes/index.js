// Scene registry. Key = value of ?scene= in the URL. Add new scenes here.
import testRoom from './test-room.js';
import cornell from './cornell.js';
import furnace from './furnace.js';
import windowRoom from './window-room.js';
import courtyard from './courtyard.js';
import city from './city.js';
import tunnel from './tunnel.js';
import house from './house.js';
import gallery from './gallery.js';
import foliage from './foliage.js';

export const SCENES = {
  'test-room': testRoom,
  'cornell': cornell,        // classic Cornell box + orbiting blue sphere: color bleeding, dynamic occluder
  'furnace': furnace,        // white furnace: must render perfectly uniform (L = 2.0); any variation is error
  'window-room': windowRoom, // sun + sky through a window only: bounce-dominated, red rug / yellow wall bleeding
  'courtyard': courtyard,    // mixed outdoor/indoor: sunlit square, deep arcade, interiors, moving lights
  'city': city,              // 70 m city grid with open interiors: performance / scale
  'tunnel': tunnel,          // long winding cave lit from its entrance + neon chamber: bounce falloff, small emitters
  'house': house,          // two-story house: multi-bounce through doorways, thin-wall leaks, overhang/stairwell, swinging door
  'gallery': gallery,        // glossy/metal roughness strip + sculptures, moving colored lights
  'foliage': foliage,        // dense thin foliage: probe-count scaling and thin-geometry leaks
};
export const DEFAULT_SCENE = 'test-room';
import meshTest from './mesh-test.js'; SCENES['mesh-test'] = meshTest; // triangle-mesh SDF bake test (sdf.js)
import sponza from './sponza.js'; SCENES['sponza'] = sponza; // Crytek Sponza glTF (assets/sponza), baked mesh SDF
import bistroInterior from './bistro-interior.js'; SCENES['bistro-interior'] = bistroInterior; // Bistro interior glTF (assets/bistro), large-scale perf
import bistroExterior from './bistro-exterior.js'; SCENES['bistro-exterior'] = bistroExterior; // Bistro exterior glTF (assets/bistro), large-scale perf
