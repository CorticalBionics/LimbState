%% Step 0: Load Data and variables

% Initialize Variables
% select which dataset and assign participant-specific variables
dataset = 4; % 1-4, {C1-1, C1-2, C2-1, C2-2}
onset.imagined = [45, 50, 55, 60];
onset.active   = [65, 70, 65, 75];
onset.passive  = [60, 60, 80, 80];
directions = [8, 8, 4, 4];
participants = {'C1', 'C1', 'C2', 'C2'};
participant = participants(dataset);
num_directions = directions(dataset);


% Initialize Global Variables
k50 = [14, 19, 6, 8]; % minimum 50 by dataset
k60 = [21, 27, 10, 12]; % minimum 60 by dataset
k80 = [16, 17, 9, 8];
k90 = [26, 29, 14, 16];
k = k80(dataset); % or 11; % 11 = average 50
conditions = {'imagined', 'active', 'passive'};
num_conditions = numel(conditions);
num_neurons = length(97:192);
num_combinations = num_conditions * num_directions;
pre = 10; post = 90-1; bin_size = 0.02;
colors = [[255/256 203/256 66/256];[219/256 17/256 89/256];[0 166/256 118/256]];

%% Part 1: Use PCA on all conditions to find a low-dimensional representation

% Load Data
load('Data_realigned.mat');
dOutput = BCIData{dataset}.Data; 

% trial average data by condition and direction
Data_trAvg_by_condir = [];
data = [];
tr_data = [];
for condition = [1,2,3]
    alignment = onset.(conditions{condition})(dataset);
    for direction = 1:num_directions
        trials_of_interest = find(dOutput{1, condition}.targloc == direction);
        condition_data = dOutput{1, condition}.fspk(97:192, trials_of_interest, alignment-pre:alignment+post) * 1/bin_size;
        Data_trAvg_by_condir = [Data_trAvg_by_condir squeeze(mean(condition_data, 2))]; % trial averaged
        data(direction).(conditions{condition}) = condition_data;
        tr_data(direction).(conditions{condition}) = squeeze(mean(condition_data, 2));
    end
end

% subtract the cross-condition mean and convert to neurons x (time*trials)
cross_condition_mean = squeeze(mean(Data_trAvg_by_condir, 2));
centeredData = Data_trAvg_by_condir - cross_condition_mean;

% run the PCA
[coeff, score, latent, ~, explained] = pca(centeredData'); 
Wpca = coeff(:, 1:k);  % 96 x k projection matrix

%%  Part 2: Isolate individual condition epochs (PCA on k-dimensional data)

% Project each condition's trial-averaged data into the shared k-dim space
proj = [];
for condition = 1:num_conditions
    c_label = conditions{condition};
    for direction = 1:num_directions
        Xraw = squeeze(mean(data(direction).(c_label), 2))';  % time x 96
        Xctr = Xraw - cross_condition_mean';
        proj(direction).(c_label) = Xctr * Wpca;  % time x k
    end
end

X_imagined_cell = getCondCell(proj, 'imagined', num_directions);
X_active_cell   = getCondCell(proj, 'active',   num_directions);
X_passive_cell  = getCondCell(proj, 'passive',  num_directions);

% print variance explained by condition
for c = 1:num_conditions
    X_reduced = cell2mat(getCondCell(proj, conditions{c}, num_directions).'); % time*dir x k
    X = cell2mat(getCondCell(tr_data, conditions{c}, num_directions)).'; % time*dir x neurons
    V = var(X, 0, 1);
    VE = var(X_reduced, 0, 1);
    fprintf('Variance explained %s: %f \n', conditions{c}, sum(VE)/sum(V))
end

%% Part 2b: Visualize full low-D space

figure(1); hold on;
smoothWindow = 6;   
for c = 1:num_conditions
    all_directions = zeros(num_directions, pre+post+1, k);
    for d=1:num_directions
        all_directions(d, :, :) = proj(d).(conditions{c}); 
        smoothed_traj = smoothdata(proj(d).(conditions{c}), 1, 'gaussian', smoothWindow);
        colors = [[255/256 203/256 66/256 0.1];[219/256 17/256 89/256 0.1];[0 166/256 118/256 0.1]]; % low alpha
        plot(smoothed_traj(1:end,1), smoothed_traj(1:end,2), 'Color', colors(c,:), 'LineWidth', 0.5);
    end
    trAvg_proj = squeeze(mean(all_directions, 1));
    smoothed_traj = smoothdata(trAvg_proj, 1, 'gaussian', smoothWindow);
    colors = [[255/256 203/256 66/256];[219/256 17/256 89/256];[0 166/256 118/256]];
    plot(smoothed_traj(1:end,1), smoothed_traj(1:end,2), 'Color', colors(c,:), 'LineWidth', 1.5);
    scatter(smoothed_traj(1,1), smoothed_traj(1,2), 50, colors(c,:), 'filled')
end

%xlabel('PC1'); ylabel('PC2');
%title('Condition trajectories in shared PCA subspace');



%% Part 3: Active-specific rotation (2nd PCA, retaining all k components)

Xcat_active = cell2mat(X_active_cell(:));           % (T * num_directions) x k
Xctr_active = Xcat_active - mean(Xcat_active, 1);
[R_active, ~, latent_active] = pca(Xctr_active);     % k x k rotation, cols sorted by descending variance

%% Part 4: Variance Alignment -- rotate Imagined and Passive into Active's orientation

[X_imagined, VA_imagined] = varianceAlignment(X_imagined_cell, R_active);
[X_passive, VA_passive]  = varianceAlignment(X_passive_cell,  R_active);

k = size(Wpca, 2); nBoot = 10000;
VA_null_imagined = chanceVarianceAlignment(X_imagined_cell, k, nBoot);
VA_null_passive  = chanceVarianceAlignment(X_passive_cell,  k, nBoot);

%% Part 4b: Visualize alignments

figure(2); hold on; % bar plots of variance in each dimension
y = [];
for c=1:num_conditions
    if c==1
        X = X_imagined;
        var_each_dim = var(X, 0, 1);
    elseif c==2
        var_each_dim = latent_active';
    elseif c==3
        X = X_passive;
        var_each_dim = var(X, 0, 1);
    end
    percent_var_by_dim = var_each_dim/sum(var_each_dim);
    y = [y; percent_var_by_dim];
    subplot(3, 1, c)
    bar(1:k, percent_var_by_dim, 'Facecolor', colors(c, :))
    ylim([0 0.22])
end


%% Part 5: Variance Alignment Index + alignment p-value

% get max misalignment for VA test with negative index
VA_min_imagined = maximallyMisalignedCurve(X_imagined_cell);
VA_min_passive  = maximallyMisalignedCurve(X_passive_cell);

% calculate p value using tails of null distribution
[VAidx_imagined, p_imagined, null_idx_imagined] = varianceAlignmentTest(VA_imagined, VA_null_imagined, VA_min_imagined);
[VAidx_passive, p_passive, null_idx_passive] = varianceAlignmentTest(VA_passive, VA_null_passive, VA_min_passive);

% display results
fprintf('Imagined VA index: %.3f, p = %.4f\n', VAidx_imagined, p_imagined);
fprintf('Passive  VA index: %.3f, p = %.4f\n', VAidx_passive, p_passive);

%% Part 5b: Plot
figure; hold on;

% get confidence intervals from null distribution
ci_lo_im = prctile(VA_null_imagined, 2.5, 1); ci_hi_im = prctile(VA_null_imagined, 97.5, 1);
ci_lo_pa = prctile(VA_null_passive,  2.5, 1); ci_hi_pa = prctile(VA_null_passive,  97.5, 1);
fill([1:k, k:-1:1], [ci_lo_im, fliplr(ci_hi_im)], colors(1,:), 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'HandleVisibility','off');
fill([1:k, k:-1:1], [ci_lo_pa, fliplr(ci_hi_pa)], colors(3,:), 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'HandleVisibility','off');

% plot Variance Alignment 
plot(1:k, VA_imagined, '-o', 'Color', colors(1,:), 'LineWidth', 2, 'DisplayName', 'Imagined -> Active orientation');
plot(1:k, VA_passive,  '-o', 'Color', colors(3,:), 'LineWidth', 2, 'DisplayName', 'Passive -> Active orientation');
yline(1, '--k', 'Perfect alignment', 'HandleVisibility','off');
xlabel('Number of dimensions (d)'); ylabel('Variance Alignment');
title(sprintf('passive: p=%.3f, imagined: p=%.3f', p_passive, p_imagined))
legend('Location', 'southeast');


%% Part 6: Permutation test: is Passive more aligned with Active than Imagined is?

k = size(Wpca, 2);
nPerm = 10000;

[obs_diff, null_diffs, p_val] = permTest_PassiveVsImagined( ...
    data, num_directions, R_active, Wpca, cross_condition_mean, k, nPerm);

fprintf('Observed VA index diff (Passive - Imagined): %.3f, p = %.4f\n', obs_diff, p_val);

% plot results
figure; histogram(null_diffs, 50); hold on;
xline(obs_diff, 'r-', 'LineWidth', 2, 'DisplayName', 'Observed diff');
xlabel('Null diff (Passive - Imagined VA index)'); ylabel('Count');
legend;


%% Part 7: Plot Across datasets with saved values:

% 80% each - filtered data
VA_idx.imagined = [-0.062; 0.170; 0.662; 0.617];
VA_idx.passive = [0.338; 0.414; 0.701; 0.757];
p_ = [0.000, 0.000, 0.4150, 0.003];

b = bar([VA_idx.imagined, VA_idx.passive]);
b(1).FaceColor = colors(1, :);
b(2).FaceColor = colors(3, :);
%% Helper Functions

% Gather each condition's k-dim trajectories into a cell array across directions
function X_cell = getCondCell(proj, cond_label, num_directions)
    X_cell = cell(1, num_directions);
    for d = 1:num_directions
        X_cell{d} = proj(d).(cond_label);
    end
end

function VA_null = chanceVarianceAlignment(X_cell_other, k, nBoot)
    % calculate own pca for normalization
    Xcat_other = cell2mat(X_cell_other(:));
    Xctr_other = Xcat_other - mean(Xcat_other, 1);
    [~, ~, latent_own] = pca(Xctr_other);
    cum_own_max = cumsum(latent_own)';

    % get null distribution of variance aligned from random QR vectors
    VA_null = zeros(nBoot, k);
    for b = 1:nBoot
        [Q, ~] = qr(randn(k));
        X_rot = Xctr_other * Q;
        cum_rand = cumsum(var(X_rot, 0, 1));
        VA_null(b, :) = cum_rand ./ cum_own_max;
    end
end

function VA_min = maximallyMisalignedCurve(X_cell_other)
    % mean subtract and pca
    Xcat_other = cell2mat(X_cell_other(:));
    Xctr_other = Xcat_other - mean(Xcat_other, 1);
    [~, ~, latent_own] = pca(Xctr_other);        % descending order (own-max normalizer)

    % worst alignment would be reversed order by variance explained
    cum_own_max = cumsum(latent_own)';
    cum_own_min = cumsum(sort(latent_own, 'ascend'))';  
    VA_min = cum_own_min ./ cum_own_max;
end


function e_ellipse = getVarEllipses(X)
    % Extract only the two dimensions you want to plot
    X_2d = X(:, [1,2]);

    % Calculate mean of these two dimensions
    Mu = mean(X_2d);

    % Set standard deviation scaling (e.g., STD = 2 for ~95% confidence)
    STD = 1; 
    conf = 2 * normcdf(STD) - 1;
    scale = chi2inv(conf, 2);
    
    % Compute scaled covariance matrix (now 2x2)
    Cov = cov(X_2d) * scale;
    
    % Perform eigen decomposition
    [V, D] = eig(Cov);
    [D, order] = sort(diag(D), 'descend');
    D = diag(D);
    V = V(:, order);
    
    % Generate points for a 2D unit circle
    t = linspace(0, 2*pi, 100);
    e_circle = [cos(t); sin(t)];
    
    % Transform circle to ellipse and shift by the mean
    VV = V * sqrt(D);
    e_ellipse = bsxfun(@plus, VV * e_circle, Mu');
end


function VA_index = vaIndexFromTrialData(trialData_by_direction, R_active, Wpca, cross_condition_mean, k)
    % trialData_by_direction: 1 x num_directions cell, each 96 x n_trials x time
    num_directions = numel(trialData_by_direction);
    X_cell = cell(1, num_directions);
    for d = 1:num_directions
        avg_trace = squeeze(mean(trialData_by_direction{d}, 2))';   % time x 96
        X_cell{d} = (avg_trace - cross_condition_mean') * Wpca;      % time x k
    end

    Xcat = cell2mat(X_cell(:));
    Xctr = Xcat - mean(Xcat, 1);

    % Rotate into fixed Active-determined orientation
    X_rot = Xctr * R_active;
    cum_in_ref = cumsum(var(X_rot, 0, 1));

    % Own-condition normalizer + min curve
    [~, ~, latent_own] = pca(Xctr);
    cum_own_max = cumsum(latent_own)';
    cum_own_min = cumsum(sort(latent_own, 'ascend'))';
    total_var = sum(latent_own);

    d_axis = 1:k;
    VA_curve = cum_in_ref ./ cum_own_max;
    VA_chance_analytic = (d_axis / k * total_var) ./ cum_own_max;
    VA_min = cum_own_min ./ cum_own_max;

    VA_index = varianceAlignmentIndex(VA_curve, VA_chance_analytic, VA_min);
end

function [obs_diff, null_diffs, p_val] = permTest_PassiveVsImagined(data, num_directions, R_active, Wpca, cross_condition_mean, k, nPerm)

    % Observed indices
    passive_trials  = cell(1, num_directions);
    imagined_trials = cell(1, num_directions);
    for d = 1:num_directions
        passive_trials{d}  = data(d).passive;    % 96 x n_p x time
        imagined_trials{d} = data(d).imagined;   % 96 x n_i x time
    end
    VA_passive_obs  = vaIndexFromTrialData(passive_trials,  R_active, Wpca, cross_condition_mean, k);
    VA_imagined_obs = vaIndexFromTrialData(imagined_trials, R_active, Wpca, cross_condition_mean, k);
    obs_diff = VA_passive_obs - VA_imagined_obs;

    % Permutations: shuffle trial labels between passive/imagined, per direction
    null_diffs = zeros(nPerm, 1);
    for p = 1:nPerm
        pseudo_passive  = cell(1, num_directions);
        pseudo_imagined = cell(1, num_directions);
        for d = 1:num_directions
            pooled = cat(2, passive_trials{d}, imagined_trials{d});  % 96 x (n_p+n_i) x time
            n_p = size(passive_trials{d}, 2);
            n_total = size(pooled, 2);
            perm_idx = randperm(n_total);
            pseudo_passive{d}  = pooled(:, perm_idx(1:n_p), :);
            pseudo_imagined{d} = pooled(:, perm_idx(n_p+1:end), :);
        end
        VA_p = vaIndexFromTrialData(pseudo_passive,  R_active, Wpca, cross_condition_mean, k);
        VA_i = vaIndexFromTrialData(pseudo_imagined, R_active, Wpca, cross_condition_mean, k);
        null_diffs(p) = VA_p - VA_i;
    end

    p_val = mean(abs(null_diffs) >= abs(obs_diff));
end

function [X_rot, VA] = varianceAlignment(X_cell_other, R_ref)
    % mean subtract
    Xcat_other = cell2mat(X_cell_other(:));
    Xctr_other = Xcat_other - mean(Xcat_other, 1);

    % Variance captured when rotated into the active reference orientation
    X_rot = Xctr_other * R_ref;
    var_in_ref_orientation = var(X_rot, 0, 1);
    cum_in_ref = cumsum(var_in_ref_orientation);

    % Normalize by max possible variance capturable in conditions own PCA
    [~, ~, latent_own] = pca(Xctr_other);
    cum_own_max = cumsum(latent_own)';
    VA = cum_in_ref ./ cum_own_max;
end

function [VA_index, area_data_chance] = varianceAlignmentIndex(VA_curve, VA_chance_mean, VA_min)
    % VA_curve, VA_chance_mean, VA_min: 1 x k vectors (same dimension axis)
    d = 1:numel(VA_curve);

    area_data_chance = trapz(d, VA_curve - VA_chance_mean);

    if area_data_chance >= 0
        norm_area = trapz(d, ones(1, numel(d)) - VA_chance_mean);   % perfect (=1) vs chance
        VA_index = area_data_chance / norm_area;
    else
        norm_area = trapz(d, VA_chance_mean - VA_min);              % chance vs maximally misaligned
        VA_index = area_data_chance / norm_area;                     % negative / positive -> negative
    end
end

function [VA_index_obs, p_val, null_indices] = varianceAlignmentTest(VA_curve, VA_null, VA_min)
    VA_chance_mean = mean(VA_null, 1);
    nBoot = size(VA_null, 1);

    % Observed index
    VA_index_obs = varianceAlignmentIndex(VA_curve, VA_chance_mean, VA_min);

    % Same index computed for each null curve (relative to the same chance mean/min)
    null_indices = zeros(nBoot, 1);
    for b = 1:nBoot
        null_indices(b) = varianceAlignmentIndex(VA_null(b, :), VA_chance_mean, VA_min);
    end

    % Two-sided p-value: fraction of null indices at least as extreme as observed
    p_val = mean(abs(null_indices) >= abs(VA_index_obs));
end