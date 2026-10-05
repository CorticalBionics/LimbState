% Picking latent state space size
% Load Data
load('Data_realigned.mat');

% initialize variables to store data
max_k = 50; num_datasets = 4;
VE_by_k = [];
VE_by_k.imagined = zeros(max_k, num_datasets); 
VE_by_k.active = zeros(max_k, num_datasets); 
VE_by_k.passive = zeros(max_k, num_datasets);

for dataset=1:num_datasets  % {C1-1, C1-2, C2-1, C2-2}
    % Step 0: Load Data and variables
    
    % Initialize Variables
    % select which dataset and assign participant-specific variables
    onset.imagined = [45, 50, 55, 60];
    onset.active   = [65, 70, 65, 75];
    onset.passive  = [60, 60, 80, 80];
    directions = [8, 8, 4, 4];
    participants = {'C1', 'C1', 'C2', 'C2'};
    participant = participants(dataset);
    num_directions = directions(dataset);
    
    
    % Initialize Global Variables
    conditions = {'imagined', 'active', 'passive'};
    num_conditions = numel(conditions);
    num_neurons = length(97:192);
    num_combinations = num_conditions * num_directions;
    pre = 10; post = 90-1; bin_size = 0.02;
    colors = [[255/256 203/256 66/256];[219/256 17/256 89/256];[0 166/256 118/256]];
    
    % Part 1: Use PCA on all conditions to find a low-dimensional representation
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
    %[coeff, score, latent, ~, explained] = pca(Data_trAvg_by_condir');

    for k=1:max_k
        Wpca = coeff(:, 1:k);  % 96 x k projection matrix
        
        %  Part 2: Isolate individual condition epochs (PCA on k-dimensional data)
        
        % Project each condition's trial-averaged data into the shared k-dim space
        proj = [];
        for condition = 1:num_conditions
            c_label = conditions{condition};
            for direction = 1:num_directions
                Xraw = squeeze(mean(data(direction).(c_label), 2))';  % time x 96
                Xctr = Xraw - cross_condition_mean';
                proj(direction).(c_label) = Xctr * Wpca;  % time x k
                %proj(direction).(c_label) = coeff * Wpca;  % time x k
            end
        end
        
        % print variance explained by condition
        for c = 1:num_conditions
            X_reduced = cell2mat(getCondCell(proj, conditions{c}, num_directions).'); % time*dir x k
            X = cell2mat(getCondCell(tr_data, conditions{c}, num_directions)).'; % time*dir x neurons
            V = var(X, 0, 1);
            VE = var(X_reduced, 0, 1);
            %fprintf('Variance explained %s: %f \n', conditions{c}, sum(VE)/sum(V))
            VE_by_k.(conditions{c})(k, dataset) =  sum(VE)/sum(V);
        end
    end
end

%% Plot

% plot for each dataset
figure (1); hold on;
alpha = 1;
threshold = 0.8;
linestyles = ["-", "-", "-", "-"];
for dataset=1:num_datasets
    for c=1:num_conditions
        colors = [[255/256 203/256 66/256 alpha];[219/256 17/256 89/256 alpha];[0 166/256 118/256 alpha]];
        subplot(1, 4, dataset)
        plot(1:max_k, VE_by_k.(conditions{c})(:, dataset), 'Color', colors(c, :), 'LineStyle', linestyles(dataset), 'LineWidth', 2)
        hold on;
        yline(threshold, '-k')
        ylim([0, 1])
        if c==3
            min_dimensions = find(VE_by_k.(conditions{c})(:, dataset)>=threshold, 1);
            xline(min_dimensions, 'Color', colors(c, :), 'LineWidth', 2)
        end
    end
end

%% Helper Functions

% Gather each condition's k-dim trajectories into a cell array across directions
function X_cell = getCondCell(proj, cond_label, num_directions)
    X_cell = cell(1, num_directions);
    for d = 1:num_directions
        X_cell{d} = proj(d).(cond_label);
    end
end