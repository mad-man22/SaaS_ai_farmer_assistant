import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import path from 'path';
import fs from 'fs';
import { mkdir } from 'fs/promises';
import { generateJSON } from '@/utils/ollama';
const ollama_model  = process.env.OLLAMA_MODEL;
const OLLAMA_BASE_URL = process.env.OLLAMA_HOST

export async function generateText(
  model: string = 'llama3',
  prompt: string,
  systemPrompt?: string
): Promise<string> {
  try {
    const requestBody: any = {
      model: model,
      prompt: prompt,
      stream: false,
    };

    if (systemPrompt) {
      requestBody.system = systemPrompt;
    }

    const response = await fetch(`${OLLAMA_BASE_URL}/api/generate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(requestBody),
    });

    if (!response.ok) {
      throw new Error(`Ollama API error: ${response.status}`);
    }

    const data = await response.json();
    return data.response;
  } catch (error) {
    console.error('Error calling Ollama API:', error);
    throw error;
  }
}


export async function POST(req: NextRequest) {
  try {
    const tempDir = path.join(process.cwd(), 'tmp');
    try {
      await mkdir(tempDir, { recursive: true });
    } catch (error) {
      console.error('Error creating temp directory:', error);
    }

    const formData = await req.formData();
    const imageFile = formData.get('image') as File;

    // accept language from form (e.g., "english", "hindi"), default to 'english'
    const langField = formData.get('language');
    const language =
      typeof langField === 'string' && langField.trim() ? langField.trim().toLowerCase() : 'english';

    if (!imageFile) {
      return NextResponse.json(
        { error: 'No image file provided' },
        { status: 400 }
      );
    }
    
    const arrayBuffer = await imageFile.arrayBuffer();
    const buffer = Buffer.from(arrayBuffer);
    
    const imagePath = path.join(tempDir, `upload-${Date.now()}.jpg`);
    await fs.promises.writeFile(imagePath, buffer);
    
    const imageBase64 = buffer.toString('base64');
    
    const pythonScript = path.join(process.cwd(), 'scripts', 'predict.py');
    
    // spawn python and send base64 via stdin to avoid ENAMETOOLONG
    // set TF_ENABLE_ONEDNN_OPTS=0 to suppress oneDNN optimization messages if desired
    const pythonCmd = process.env.PYTHON_PATH || 'python';
    const envForPython = { ...process.env, TF_ENABLE_ONEDNN_OPTS: process.env.TF_ENABLE_ONEDNN_OPTS ?? '0' };

    const result = await new Promise<any>((resolve, reject) => {
      const python = spawn(pythonCmd, [pythonScript], { stdio: ['pipe', 'pipe', 'pipe'], env: envForPython });
      let stdout = '';
      let stderr = '';

      python.stdin.write(imageBase64);
      python.stdin.end();

      python.stdout.on('data', (chunk) => {
        const s = chunk.toString();
        stdout += s;
        console.log('[predict.py stdout]', s);
      });

      python.stderr.on('data', (chunk) => {
        const s = chunk.toString();
        stderr += s;
        console.warn('[predict.py stderr]', s);
      });

      python.on('error', (err) => reject(new Error(`Failed to start Python process: ${err.message}`)));

      python.on('close', async (code) => {
        // cleanup temp file
        try { await fs.promises.unlink(imagePath); } catch (e) { /* ignore */ }

        const out = stdout.trim();
        const errOut = stderr.trim();

        // Always include both outputs in the error for debugging
        if (code !== 0) {
          return reject(new Error(`Python exited with code ${code}\nSTDERR:\n${errOut}\nSTDOUT:\n${out}`));
        }
        if (!out) {
          return reject(new Error(`No output from Python script\nSTDERR:\n${errOut}`));
        }
        try {
          const parsed = JSON.parse(out);
          if (parsed.error) return reject(new Error(parsed.error + '\n' + JSON.stringify({ stderr: errOut })));
          resolve(parsed);
        } catch (e) {
          return reject(new Error(`Failed to parse Python output: ${e instanceof Error ? e.message : String(e)}\nSTDOUT:\n${out}\nSTDERR:\n${errOut}`));
        }
      });
    });
    
    if (result.error) {
      return NextResponse.json({ error: result.error }, { status: 500 });
    }

    // Get treatment information from Ollama
    const prompt = `Please provide detailed information about ${result.disease} in plants, including its symptoms, treatment methods, and prevention measures.`;
    const systemPrompt = `You are an agricultural expert specializing in plant diseases. Provide comprehensive and practical information. ALWAYS RESPOND IN ${language.toUpperCase()}.`;

    const treatmentInfo = await generateText(ollama_model, prompt, systemPrompt);
    
    return NextResponse.json({
      disease: result.disease,
      confidence: result.confidence,
      date: result.date,
      language,
      treatmentInfo: treatmentInfo
    });
  } catch (error) {
    console.error('Error processing image:', error);
    return NextResponse.json(
      { error: 'Failed to process the image', details: String(error) },
      { status: 500 }
    );
  }
}

export const config = {
  api: {
    bodyParser: false,
    responseLimit: '10mb',
  },
};