function make_matlab_reference(matlab_model_root, out_file)
% MAKE_MATLAB_REFERENCE Save outputs of the original MATLAB/MEX BEZ2018a
% model for the Python regression tests (tests/test_matlab_reference.py).
%
%   make_matlab_reference('/path/to/BEZ2018a_model', 'tests/reference/matlab_reference.mat')
%
% The synapse cases record the fGn that the MEX file received (through a
% shadowing ffGn_2018a.m) and restore the twister stream afterwards, so
% that the spike generator's rand() calls start from rng(seed,'twister').
% numpy.random.RandomState(seed) produces the same uniform numbers.

addpath(fullfile(matlab_model_root, 'tools'));
setup_paths();

% --- shadow ffGn_2018a so the fGn passed to the MEX file is recorded -----
shadow_dir = fullfile(tempdir, 'bez2018a_ffgn_shadow');
if ~exist(shadow_dir, 'dir'), mkdir(shadow_dir); end
src = fileread(fullfile(matlab_model_root, 'src', 'model', 'ffGn_2018a.m'));
src = strrep(src, 'function y = ffGn_2018a(', 'function y = ffGn_2018a_orig(');
fid = fopen(fullfile(shadow_dir, 'ffGn_2018a_orig.m'), 'w'); fwrite(fid, src); fclose(fid);
fid = fopen(fullfile(shadow_dir, 'ffGn_2018a.m'), 'w');
fprintf(fid, ['function y = ffGn_2018a(varargin)\n' ...
    'global FFGN_LOG\n' ...
    's = rng;\n' ...
    'y = ffGn_2018a_orig(varargin{:});\n' ...
    'rng(s);\n' ...
    'FFGN_LOG = y;\n' ...
    'end\n']);
fclose(fid);
addpath(shadow_dir, '-begin');
rehash path;
global FFGN_LOG

Fs = 100e3;
ref = struct();

% --- stimuli ---------------------------------------------------------------
T = 50e-3; rt = 2.5e-3;
t = 0:1/Fs:T-1/Fs; mxpts = numel(t); irpts = rt*Fs;
tone = @(f, db) local_ramp(sqrt(2)*20e-6*10^(db/20)*sin(2*pi*f*t), irpts, mxpts);

[speech, fs_speech] = audioread(fullfile(matlab_model_root, 'assets', 'defineit.wav'));
speech = resample(speech(:,1), Fs, fs_speech).';
speech = speech(1:round(0.15*Fs));
speech = speech / rms(speech) * 20e-6 * 10^(65/20);
ref.speech = speech;

% --- resample ---------------------------------------------------------------
rng(5, 'twister');
x = randn(1, 1003);
ref.resample_x = x;
ref.resample_1_10 = resample(x, 1, 10);
ref.resample_1000_1 = resample(x(1:20), 1000, 1);
ref.resample_100k_44k = resample(x, 100000, 44000);

% --- frozen fGn ------------------------------------------------------------
ref.ffgn_N = [500 3456 20001];
ref.ffgn_mu = [0.1 5 100];
for i = 1:numel(ref.ffgn_N)
    ref.(sprintf('ffgn_frozen_%d', i)) = ffGn_2018a_orig(ref.ffgn_N(i), 1e-4, 0.9, 0, ref.ffgn_mu(i));
end

% --- IHC -------------------------------------------------------------------
% columns: stimulus (1 tone 60 dB at CF, 2 tone 90 dB at CF, 3 speech), CF, nrep, reptime, cohc, cihc, species
ihc_cases = [ ...
    1  1000  1  0.1   1.0 1.0 1; ...
    2  4000  2  0.06  1.0 1.0 1; ...
    1   250  1  0.08  1.0 1.0 2; ...
    2  1000  1  0.1   0.5 0.8 2; ...
    3   500  1  0.2   1.0 1.0 2; ...
    3  2500  1  0.2   0.2 0.3 2; ...
    3  8000  1  0.2   0.0 1.0 2; ...
    3 16000  1  0.2   1.0 0.0 2; ...
    3  1500  1  0.2   0.7 0.9 3; ...
    1 30000  1  0.06  1.0 1.0 1];
ref.ihc_cases = ihc_cases;
for i = 1:size(ihc_cases, 1)
    c = ihc_cases(i, :);
    pin = local_stim(c(1), c(2), tone, speech);
    ref.(sprintf('ihc_pin_%d', i)) = pin;
    ref.(sprintf('ihc_out_%d', i)) = model_IHC_BEZ2018a(pin, c(2), c(3), 1/Fs, c(4), c(5), c(6), c(7));
end

% --- synapse ---------------------------------------------------------------
% columns: ihc case, nrep, noiseType, implnt, spont, tabs, trel, expliketype, seed
syn_cases = [ ...
     1  1 1 0 100   0.6e-3 0.6e-3 1 11; ...
     1  1 0 0 100   0.6e-3 0.6e-3 1 12; ...
     5  1 0 0   0.1 0.7e-3 0.5e-3 1 13; ...
     5  1 1 0   5   0.3e-3 0.2e-3 1 14; ...
     6  1 0 0  60   0.6e-3 0.6e-3 1 15; ...
     4 10 1 0  80   0.6e-3 0.6e-3 1 16; ...
     3  1 0 1  50   0.6e-3 0.6e-3 1 17; ...
     5  1 0 0  50   0.6e-3 0.6e-3 0 18; ...
     5  1 0 0  50   0.6e-3 0.6e-3 2 19; ...
     5  1 0 0  50   0.6e-3 0.6e-3 3 20; ...
     7  1 0 0   1   0.6e-3 0.6e-3 1 21];
ref.syn_cases = syn_cases;
for i = 1:size(syn_cases, 1)
    c = syn_cases(i, :);
    cfg = ihc_cases(c(1), :);
    pin = local_stim(cfg(1), cfg(2), tone, speech);
    vihc = model_IHC_BEZ2018a(pin, cfg(2), c(2), 1/Fs, cfg(4), cfg(5), cfg(6), cfg(7));
    rng(c(9), 'twister');
    [psth, meanrate, varrate, synout, trd, trel] = model_Synapse_BEZ2018a( ...
        vihc, cfg(2), c(2), 1/Fs, c(3), c(4), c(5), c(6), c(7), c(8));
    p = sprintf('syn_%d_', i);
    ref.([p 'vihc']) = vihc;
    ref.([p 'noise']) = FFGN_LOG;
    ref.([p 'psth']) = psth;
    ref.([p 'meanrate']) = meanrate;
    ref.([p 'varrate']) = varrate;
    ref.([p 'synout']) = synout;
    ref.([p 'trd']) = trd;
    ref.([p 'trel']) = trel;
end

% --- fitaudiogram2 ---------------------------------------------------------
ref.ag_fs = [250 500 750 1000 1500 2000 3000 4000 6000 8000];
ref.ag_dbloss = [ 0 5 5 10 15 20 30 45 60 70; ...
                 10 10 15 20 25 35 40 50 55 65; ...
                 40 45 50 55 60 70 75 80 90 95];
CFs = logspace(log10(125), log10(16e3), 50);
ref.fit_CFs = CFs;
for sp = 1:3
    for a = 1:size(ref.ag_dbloss, 1)
        dbloss = interp1(ref.ag_fs, ref.ag_dbloss(a,:), CFs, 'linear', 'extrap');
        [cohc, cihc, ohc_loss] = fitaudiogram2(CFs, dbloss, sp);
        ref.(sprintf('fit_%d_%d_dbloss', sp, a)) = dbloss;
        ref.(sprintf('fit_%d_%d_cohc', sp, a)) = cohc;
        ref.(sprintf('fit_%d_%d_cihc', sp, a)) = cihc;
        ref.(sprintf('fit_%d_%d_ohcloss', sp, a)) = ohc_loss;
    end
end

% --- analysis helpers -------------------------------------------------------
rng(7, 'twister');
img1 = 255*rand(20, 31);
img2 = img1 + 40*randn(20, 31);
ref.ssim_img1 = img1;
ref.ssim_img2 = img2;
w.alpha = 1; w.beta = 0; w.gamma = 1;
[ref.nsim_rect3, ref.nsim_rect3_map] = mssim_v2(img1, img2, w, ones(3,3), 0);
w2.alpha = 1; w2.beta = 1; w2.gamma = 1;
[ref.ssim_rect4] = mssim_v2(img1, img2, w2, ones(4,4), 0);
[ref.ssim_gauss5] = mssim_v2(img1, img2, w2, ones(5,5), 1);
ref.filter2_even = filter2(ones(2), magic(4), 'same');
ref.spl_x = speech(1:5000);
ref.spl_scalar = spl(ref.spl_x, 'air');
ref.spl_moving = spl(ref.spl_x, 'air', 0.002, Fs);
ref.spl_moving_even = spl(ref.spl_x, 'air', 64);

rmpath(shadow_dir);
save(out_file, '-struct', 'ref', '-v7');
fprintf('Saved %s\n', out_file);
end

function pin = local_ramp(pin, irpts, mxpts)
pin(1:irpts) = pin(1:irpts).*(0:(irpts-1))/irpts;
pin((mxpts-irpts):mxpts) = pin((mxpts-irpts):mxpts).*(irpts:-1:0)/irpts;
end

function pin = local_stim(kind, cf, tone, speech)
switch kind
    case 1, pin = tone(cf, 60);
    case 2, pin = tone(cf, 90);
    case 3, pin = speech;
end
end
