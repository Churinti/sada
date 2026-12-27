import * as vscode from 'vscode';
import { execFile } from 'child_process';
import * as path from 'path';

export function activate(context: vscode.ExtensionContext) {
    const cmd = vscode.commands.registerCommand('sada.analyzeFile', () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showErrorMessage('Nenhum arquivo ativo.');
            return;
        }
        const filePath = editor.document.fileName;
        const cliPath = process.env.SADA_CLI_PATH || 'cli.py';
        const python = process.env.SADA_PYTHON || 'python';
        const args = [cliPath, filePath, '--json'];
        if (process.env.SADA_MODEL) {
            args.push('--model', process.env.SADA_MODEL);
        }
        if (process.env.SADA_QUANTIZE && ['1', 'true', 'True'].includes(process.env.SADA_QUANTIZE.trim())) {
            args.push('--quantize');
        }
        const cwd = path.dirname(cliPath) !== '.' ? path.dirname(cliPath) : undefined;
        execFile(python, args, { cwd }, (err, stdout, stderr) => {
            if (err) {
                vscode.window.showErrorMessage(`SADA erro: ${stderr || err.message}`);
                return;
            }
            try {
                const data = JSON.parse(stdout);
                const res = Array.isArray(data) ? data[0] : data;
                const alerts = res && res.alertas ? res.alertas.length : 0;
                vscode.window.showInformationMessage(`SADA: ${alerts} alerta(s) em ${path.basename(filePath)}`);
            } catch (e) {
                vscode.window.showErrorMessage('Falha ao parsear saida SADA.');
            }
        });
    });
    context.subscriptions.push(cmd);
}

export function deactivate() {}
