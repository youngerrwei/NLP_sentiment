% 读取Excel文件
excel_file = 'data3.xlsx';
try
    % 读取Excel文件，保留原始列名
    T = readtable(excel_file, 'TextType', 'string', 'VariableNamingRule', 'preserve');
    
    % 显示所有列名，用于调试
    fprintf('Excel文件中的列名：\n');
    for i = 1:length(T.Properties.VariableNames)
        fprintf('%d. %s\n', i, T.Properties.VariableNames{i});
    end
    
    % 检查列名是否存在（使用模糊匹配，提高容错性）
    message_col_idx = find(contains(T.Properties.VariableNames, '留言内容'));
    reply_col_idx = find(contains(T.Properties.VariableNames, '答复内容'));
    
    if isempty(message_col_idx) || isempty(reply_col_idx)
        error('Excel文件中未找到列');
    end
    
    % 提取需要的列
    message_content = T.(T.Properties.VariableNames{message_col_idx});
    reply_content = T.(T.Properties.VariableNames{reply_col_idx});
    
    % 数据清洗：去除空值
    message_content = message_content(~ismissing(message_content) & message_content ~= "");
    reply_content = reply_content(~ismissing(reply_content) & reply_content ~= "");
    
    % 合并两列文本
    all_text = [message_content; reply_content];
    
    % 数据清洗：去除重复文本
    unique_text = unique(all_text);
    
    % 数据清洗：去除空格和标点符号（可选，根据BERT训练需求）
    cleaned_text = replace(unique_text, [" "], "");
    % , "，", "。", "！", "？", "；", "：", "（", "）", "【", "】", "、", " ", "’", "“", "”"
    
    % 创建结果表格
    result_table = table(cleaned_text, 'VariableNames', {'text'});
    
    % 保存为Excel文件（追加模式）
    output_file = 'Government.xlsx';
    
    % 检查文件是否存在，如果不存在则创建并添加表头
    if exist(output_file, 'file')
        % 读取现有数据
        existing_data = readtable(output_file);
        
        % 合并表格
        combined_data = [existing_data; result_table];
        
        % 覆盖写入合并后的数据
        writetable(combined_data, output_file);
        
        fprintf('已将数据追加到现有文件，共添加 %d 行\n', height(result_table));
    else
        % 创建新文件
        writetable(result_table, output_file);
        fprintf('已创建新文件并写入数据，共 %d 行\n', height(result_table));
    end
    
catch ME
    fprintf('处理过程中出现错误: %s\n', ME.message);
end     