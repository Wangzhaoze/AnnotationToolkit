import fs from 'node:fs';
import {getBoxCorners,projectLidarPointToImage,getCameraProjectionCalibration} from '../apps/web/src/lib/cameraProjection.js';
const root=new URL('../reports/radelft_scene6_v4/tracking_v1/',import.meta.url);
const fixtures=JSON.parse(fs.readFileSync(new URL('projection_fixture.json',root),'utf8'));
let cornerError=0,pixelError=0,count=0;
for(const row of fixtures){
 const points=getBoxCorners(row.box),cal=getCameraProjectionCalibration(row.calibration);
 points.forEach((p,i)=>{
  ['x','y','z'].forEach((a,k)=>{cornerError=Math.max(cornerError,Math.abs(p[a]-row.corners[i][k]));});
  const pixel=projectLidarPointToImage(p,cal.projectionMatrix,cal.lidarToCameraMatrix),expected=row.pixels[i];
  if(Boolean(pixel)!==Boolean(expected))throw new Error('Visibility differs');
  if(pixel){pixelError=Math.max(pixelError,Math.abs(pixel.u-expected[0]),Math.abs(pixel.v-expected[1]));count++;}
 });
}
if(cornerError>1e-8||pixelError>1e-4)throw new Error(`Projection mismatch ${cornerError},${pixelError}`);
const result={boxes:fixtures.length,visible_corners:count,max_native_corner_difference_m:cornerError,max_pixel_difference:pixelError};
fs.writeFileSync(new URL('browser_projection_verification.json',root),JSON.stringify(result,null,2));
console.log(JSON.stringify(result));
