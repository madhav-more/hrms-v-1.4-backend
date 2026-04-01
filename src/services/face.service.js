import * as faceapi from '@vladmandic/face-api';
import * as tf from '@tensorflow/tfjs-node';
import canvas from 'canvas';
import path from 'path';
import { fileURLToPath } from 'url';

// Monkey patch once
const { Canvas, Image, ImageData, loadImage } = canvas;
faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MODEL_PATH = path.join(__dirname, '../static/models');

let modelsLoaded = false;

export const loadModels = async () => {
  if (modelsLoaded) return;
  try {
    await tf.ready();
    await faceapi.nets.tinyFaceDetector.loadFromDisk(MODEL_PATH);
    await faceapi.nets.faceLandmark68Net.loadFromDisk(MODEL_PATH);
    await faceapi.nets.faceRecognitionNet.loadFromDisk(MODEL_PATH);
    modelsLoaded = true;
    console.log('TFJS Backend:', tf.getBackend());
    console.log('Face-api models loaded successfully');
  } catch (error) {
    console.error('Error loading face-api models:', error);
    throw error;
  }
};

export const getDescriptorFromImage = async (base64Image) => {
  try {
    await loadModels();
    
    // Remove data:image/jpeg;base64, prefix if exists
    const base64Data = base64Image.replace(/^data:image\/\w+;base64,/, '');
    const imgBuffer = Buffer.from(base64Data, 'base64');
    
    const img = await loadImage(imgBuffer);
    
    // Create a canvas to draw the image to ensuring its format
    const cv = new Canvas(img.width, img.height);
    const ctx = cv.getContext('2d');
    ctx.drawImage(img, 0, 0);

    const detection = await faceapi
      .detectSingleFace(cv, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks()
      .withFaceDescriptor();

    if (!detection) {
      return null;
    }

    return Array.from(detection.descriptor);
  } catch (error) {
    console.error('Error in face detection:', error);
    return null; // Gracefully handle instead of crashing
  }
};

export const verifyFaceMatch = (descriptor1, descriptor2, threshold = 0.6) => {
  try {
    if (!descriptor1 || !descriptor2) return { isMatch: false, distance: 1.0 };
    
    const distance = faceapi.euclideanDistance(
      new Float32Array(descriptor1),
      new Float32Array(descriptor2)
    );
    
    return {
      isMatch: distance <= threshold,
      distance
    };
  } catch (error) {
    console.error('Error in face match:', error);
    return { isMatch: false, distance: 1.0 };
  }
};
