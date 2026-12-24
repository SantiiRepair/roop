use anyhow::{Context, Result, bail};
use std::ops::Range;

const GRAPH: u64 = 7;
const NODE: u64 = 1;
const NODE_INPUT: u64 = 1;
const NODE_OUTPUT: u64 = 2;
const NODE_TYPE: u64 = 4;
const FLOAT: u8 = 1;
const FLOAT16: u8 = 10;

struct Field {
    number: u64,
    // including the tag and the length
    range: Range<usize>,
    value: Range<usize>,
}

fn read_varint(data: &[u8], position: &mut usize) -> Result<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let byte = *data.get(*position).context("invalid protobuf")?;
        *position += 1;
        value |= ((byte & 127) as u64) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    bail!("invalid protobuf")
}

fn write_varint(output: &mut Vec<u8>, mut value: usize) {
    while value >= 128 {
        output.push(value as u8 | 128);
        value >>= 7;
    }
    output.push(value as u8);
}

fn write_field(output: &mut Vec<u8>, number: u64, value: &[u8]) {
    write_varint(output, (number << 3 | 2) as usize);
    write_varint(output, value.len());
    output.extend_from_slice(value);
}

fn read_fields(data: &[u8], range: Range<usize>) -> Result<Vec<Field>> {
    let (mut fields, mut position) = (Vec::new(), range.start);
    while position < range.end {
        let start = position;
        let tag = read_varint(data, &mut position)?;
        let length = match tag & 7 {
            0 => {
                read_varint(data, &mut position)?;
                0
            }
            1 => 8,
            2 => read_varint(data, &mut position)? as usize,
            5 => 4,
            _ => bail!("invalid protobuf"),
        };
        let end = position.checked_add(length).filter(|end| *end <= range.end).context("invalid protobuf")?;
        fields.push(Field { number: tag >> 3, range: start..end, value: position..end });
        position = end;
    }
    Ok(fields)
}

fn write_cast(output: &mut Vec<u8>, from: &[u8], to: &[u8], data_type: u8) {
    let mut node = Vec::new();
    write_field(&mut node, NODE_INPUT, from);
    write_field(&mut node, NODE_OUTPUT, to);
    write_field(&mut node, NODE_TYPE, b"Cast");
    // attribute "to" of the type int
    write_field(&mut node, 5, &[10, 2, b't', b'o', 24, data_type, 160, 1, 2]);
    write_field(output, NODE, &node);
}

// directml miscalculates the instance normalization in half precision
pub fn cast_instance_normalization(model: &[u8]) -> Result<Vec<u8>> {
    let graph = read_fields(model, 0..model.len())?.into_iter().find(|field| field.number == GRAPH).context("invalid model")?;
    let mut nodes = Vec::new();
    for node in read_fields(model, graph.value.clone())?.into_iter().filter(|field| field.number == NODE) {
        let fields = read_fields(model, node.value.clone())?;
        if !fields.iter().any(|field| field.number == NODE_TYPE && &model[field.value.clone()] == b"InstanceNormalization") {
            continue;
        }
        let (mut output, mut body, mut last) = (Vec::new(), Vec::new(), Vec::new());
        for field in &fields {
            let value = &model[field.value.clone()];
            let name = [value, format!("_float_{}", node.range.start).as_bytes()].concat();
            match field.number {
                NODE_INPUT => {
                    write_cast(&mut output, value, &name, FLOAT);
                    write_field(&mut body, NODE_INPUT, &name);
                }
                NODE_OUTPUT => {
                    write_cast(&mut last, &name, value, FLOAT16);
                    write_field(&mut body, NODE_OUTPUT, &name);
                }
                _ => body.extend_from_slice(&model[field.range.clone()]),
            }
        }
        write_field(&mut output, NODE, &body);
        output.extend(last);
        nodes.push((node.range, output));
    }
    let length = nodes.iter().fold(graph.value.len(), |length, (range, node)| length + node.len() - range.len());
    let mut output = Vec::with_capacity(model.len() + length - graph.value.len() + 16);
    output.extend_from_slice(&model[..graph.range.start]);
    write_varint(&mut output, (GRAPH << 3 | 2) as usize);
    write_varint(&mut output, length);
    let mut position = graph.value.start;
    for (range, node) in nodes {
        output.extend_from_slice(&model[position..range.start]);
        output.extend(node);
        position = range.end;
    }
    output.extend_from_slice(&model[position..]);
    Ok(output)
}
